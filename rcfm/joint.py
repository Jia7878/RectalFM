import copy
import hashlib
import math
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from .model import FoundationModel
from .losses import structure_loss, gather_tensor, gather_objects
from .train import autocast, move_images, rng_state, restore_rng


def is_clip_parameter(name):
    return name == "logit_scale" or name.startswith(
        ("text_model.", "text_projection.", "image_projection.")
    )


class DINOHead(nn.Module):

    def __init__(self, dim, prototypes=8192, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        self.weight = nn.Parameter(torch.empty(prototypes, bottleneck))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x):
        x = F.normalize(self.mlp(x).float(), dim=-1, eps=1e-06)
        return F.linear(x, F.normalize(self.weight.float(), dim=-1, eps=1e-06))


class JointModel(FoundationModel):

    def __init__(self, cfg, with_text=True):
        super().__init__(cfg, with_text)
        self.dino_head = DINOHead(
            self.encoder.backbone.config.hidden_size,
            cfg["joint"].get("prototypes", 8192),
            cfg["joint"].get("head_hidden", 2048),
            cfg["joint"].get("head_bottleneck", 256),
        )
        if cfg.get("ibot", {}).get("enabled", False):
            from .ibot import validate_ibot

            validate_ibot(cfg)
            c = cfg["ibot"]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg["seed"] + 104729)
                self.ibot_head = DINOHead(
                    self.encoder.backbone.config.hidden_size,
                    c["prototypes"],
                    c.get("head_hidden", 2048),
                    c.get("head_bottleneck", 256),
                )
            self.register_buffer("ibot_center", torch.zeros(1, c["prototypes"]))
        if cfg["joint"]["clip_weight"] == 0:
            for name, parameter in self.named_parameters():
                if is_clip_parameter(name):
                    parameter.requires_grad_(False)


def make_dino_teacher(model):
    modules = {
        "backbone": copy.deepcopy(model.encoder.backbone),
        "head": copy.deepcopy(model.dino_head),
    }
    if hasattr(model, "ibot_head"):
        modules["ibot_head"] = copy.deepcopy(model.ibot_head)
    return nn.ModuleDict(modules).eval().requires_grad_(False)


@torch.no_grad()
def update_dino_teacher(teacher, model, decay):
    sources = [("backbone", model.encoder.backbone), ("head", model.dino_head)]
    if hasattr(model, "ibot_head"):
        sources.append(("ibot_head", model.ibot_head))
    for name, source in sources:
        for target, param in zip(teacher[name].parameters(), source.parameters()):
            target.lerp_(param, 1 - decay)
        for target, buffer in zip(teacher[name].buffers(), source.buffers()):
            target.copy_(buffer)


def semantic_masks(rows, device):
    keys = ("t_stage", "n_stage", "emvi", "mrf")
    signature = [tuple((r.get("labels", {}).get(k) for k in keys)) for r in rows]
    complete = [all((v is not None and v >= 0 for v in sig)) for sig in signature]
    positives = torch.tensor(
        [[r["id"] == s["id"] for s in rows] for r in rows], device=device
    )
    negatives = torch.tensor(
        [
            [
                r["patient_id"] != s["patient_id"]
                and (
                    not (complete[i] and complete[j] and (signature[i] == signature[j]))
                )
                for (j, s) in enumerate(rows)
            ]
            for (i, r) in enumerate(rows)
        ],
        device=device,
    )
    return (positives, positives | negatives)


def global_objective(model, features, rows, clip_weight, text_features=None):
    z = gather_tensor(features)
    if clip_weight == 0:
        rows = gather_objects(rows)
        structured = structure_loss(model, z, rows)
        zero = structured.detach().new_zeros(())
        return (
            structured,
            {
                "structure": structured.detach(),
                "clip": zero,
                "valid_negatives": zero,
                "global_batch": len(rows),
            },
        )
    texts = gather_tensor(
        model.encode_text([r["text"] for r in rows])
        if text_features is None
        else text_features
    )
    rows = gather_objects(rows)
    structured = structure_loss(model, z, rows)
    a = F.normalize(model.image_projection(z).float(), dim=-1)
    b = F.normalize(texts.float(), dim=-1)
    (positive, allowed) = semantic_masks(rows, z.device)
    logits = (a @ b.T * model.logit_scale.exp().clamp(max=100)).masked_fill(
        ~allowed, -torch.inf
    )
    pos = logits.masked_fill(~positive, -torch.inf)
    clip = (
        logits.logsumexp(1)
        - pos.logsumexp(1)
        + (logits.logsumexp(0) - pos.logsumexp(0))
    ).mean() / 2
    return (
        structured + clip_weight * clip,
        {
            "structure": structured.detach(),
            "clip": clip.detach(),
            "valid_negatives": (allowed & ~positive).sum(1).float().mean().detach(),
            "global_batch": len(rows),
        },
    )


def seeded_generator(device, seed, step, exam, purpose):
    value = int.from_bytes(
        hashlib.sha256(f"{seed}:{step}:{exam}:{purpose}".encode()).digest()[:8],
        "little",
    )
    return torch.Generator(device=device).manual_seed(value % (2**63 - 1))


def uniform(g, lo, hi, device):
    return lo + (hi - lo) * torch.rand((), generator=g, device=device).item()


def rotate_full_fov(pixels, mask, angle):
    (c, s) = (math.cos(angle), math.sin(angle))
    extent = abs(c) + abs(s)
    theta = pixels.new_tensor(
        [[extent * c, -extent * s, 0], [extent * s, extent * c, 0]]
    )
    grid = F.affine_grid(
        theta[None].expand(len(pixels), -1, -1), pixels.shape, align_corners=False
    )
    return (
        F.grid_sample(pixels, grid, mode="bilinear", align_corners=False),
        F.grid_sample(mask, grid, mode="nearest", align_corners=False),
    )


def intensity(x, mask, g, strong=False):
    gamma = uniform(g, 0.7 if strong else 0.8, 1.3 if strong else 1.2, x.device)
    contrast = uniform(g, 0.8 if strong else 0.9, 1.2 if strong else 1.1, x.device)
    sigma = uniform(g, 0, 0.02, x.device)
    noise = torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * sigma
    return ((x.clamp(0, 1).pow(gamma) - 0.5) * contrast + 0.5 + noise).clamp(
        0, 1
    ) * mask


def augment_main(images, row, cfg, step):
    out = {}
    for m, e in images.items():
        g = seeded_generator(
            e["pixels"].device, cfg["seed"], step, row["id"], "main:" + m
        )
        angle = uniform(g, -10, 10, e["pixels"].device) * math.pi / 180
        (pixels, mask) = rotate_full_fov(e["pixels"], e["spatial_coverage"], angle)
        out[m] = {
            "pixels": intensity(pixels, mask, g),
            "positions": e["positions"],
            "coverage": mask.mean((1, 2, 3)),
        }
    return out


def augment_aux(x, mask, g, return_coverage=False):
    size = x.shape[-1]
    fraction = uniform(g, 0.65, 1, x.device)
    side = max(2, int(size * fraction))
    top = int(uniform(g, 0, size - side + 1, x.device))
    left = int(uniform(g, 0, size - side + 1, x.device))
    x = F.interpolate(
        x[:, :, top : top + side, left : left + side],
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )
    mask = F.interpolate(
        mask[:, :, top : top + side, left : left + side],
        size=(size, size),
        mode="nearest",
    )
    (x, mask) = rotate_full_fov(x, mask, uniform(g, -15, 15, x.device) * math.pi / 180)
    pixels = intensity(x, mask, g, strong=True)
    return (pixels, mask) if return_coverage else pixels


def auxiliary_views(images, rows, cfg, step, return_coverage=False):
    (first, second, weights) = ([], [], [])
    (first_masks, second_masks, keys) = ([], [], [])
    for exam, row in zip(images, rows):
        for m, e in exam.items():
            g = seeded_generator(
                e["pixels"].device, cfg["seed"], step, row["id"], "dino:" + m
            )
            n = min(cfg["joint"]["slices_per_modality"], len(e["pixels"]))
            indices = torch.randperm(
                len(e["pixels"]), generator=g, device=e["pixels"].device
            )[:n]
            (x, mask) = (e["pixels"][indices], e["spatial_coverage"][indices])
            a = augment_aux(x, mask, g, return_coverage)
            b = augment_aux(x, mask, g, return_coverage)
            if return_coverage:
                first.append(a[0])
                first_masks.append(a[1])
                second.append(b[0])
                second_masks.append(b[1])
                keys.extend(
                    (f"{row['id']}:{m}:{int(i)}" for i in indices.cpu().tolist())
                )
            else:
                first.append(a)
                second.append(b)
            weights.extend([1 / (len(images) * len(exam) * n)] * n)
    result = (
        torch.cat(first),
        torch.cat(second),
        torch.tensor(weights, device=first[0].device),
    )
    if return_coverage:
        result += (torch.cat(first_masks), torch.cat(second_masks), keys)
    return result


def aggregate_features(encoder, features, images):
    if hasattr(encoder, "pool_modalities"):
        return encoder.fuse_modalities(*encoder.pool_modalities(features, images))
    offset = 0
    exams = []
    for exam in images:
        seq = {}
        for m, entry in exam.items():
            n = len(entry["pixels"])
            seq[m] = encoder.pool_sequence(features[offset : offset + n], entry, m)
            offset += n
        exams.append(encoder.fuse(seq, set(seq)))
    assert offset == len(features)
    return torch.stack(exams)


def dino_cross_view(student, teacher, center, student_temp=0.1, teacher_temp=0.04):
    targets = F.softmax((teacher.detach().float() - center) / teacher_temp, dim=-1)
    logp = F.log_softmax(student.float() / student_temp, dim=-1)
    per = -(targets[0] * logp[1] + targets[1] * logp[0]).sum(-1) / 2
    entropy = -(targets * targets.clamp_min(1e-12).log()).sum(-1).mean(0)
    return (per, targets, entropy)


def joint_step(
    model,
    teacher,
    center,
    batch,
    cfg,
    device,
    step,
    updates_per_epoch,
    ddp=None,
    modality_teacher=None,
):
    rows = [s["row"] for s in batch]
    originals = [move_images(s, device) for s in batch]
    images = [augment_main(x, r, cfg, step) for (x, r) in zip(originals, rows)]
    pixels = torch.cat([e["pixels"] for x in images for e in x.values()])
    chunk = cfg["slice_chunk"]
    rngs = []
    features = []
    with torch.no_grad(), autocast(device):
        for p in pixels.split(chunk):
            rngs.append(rng_state())
            features.append(model.encoder.encode_slices(p))
    leaves = torch.cat(features).detach().requires_grad_()
    del features
    ramp = min(1.0, (step + 1) / updates_per_epoch)
    sync = ddp.no_sync() if ddp is not None else nullcontext()
    with sync:
        with autocast(device):
            if cfg.get("modality_dropout", {}).get("enabled"):
                from .fused_training import sample_keeps, dual_view_objective

                (tokens, present) = model.encoder.pool_modalities(leaves, images)
                keeps = sample_keeps(images, rows, cfg["seed"], step)
                (full, subset) = model.encoder.fuse_views(tokens, present, keeps)
                (loss, metrics) = dual_view_objective(
                    model,
                    full,
                    subset,
                    rows,
                    cfg["joint"]["clip_weight"] * ramp,
                    images,
                    keeps,
                )
            else:
                full = aggregate_features(model.encoder, leaves, images)
                (loss, metrics) = global_objective(
                    model, full, rows, cfg["joint"]["clip_weight"] * ramp
                )
        loss.backward()
        feature_grad = leaves.grad.detach()
        del leaves, full, loss
        after = rng_state()
        for p, grad, state in zip(pixels.split(chunk), feature_grad.split(chunk), rngs):
            restore_rng(state)
            with autocast(device):
                output = model.encoder.encode_slices(p)
            output.backward(grad)
        restore_rng(after)
        del feature_grad, pixels, images, output
        ibot_enabled = cfg.get("ibot", {}).get("enabled", False)
        views = auxiliary_views(
            originals, rows, cfg, step, return_coverage=ibot_enabled
        )
        del originals
        (v1, v2, weight) = views[:3]
        if ibot_enabled:
            from .ibot import PatchAccumulator, patch_masks

            (coverage1, coverage2, view_keys) = views[3:]
            ibot_accumulator = PatchAccumulator(model)
        dino_total = torch.zeros((), device=device)
        entropy_total = torch.zeros_like(dino_total)
        center_sum = torch.zeros_like(center)
        prob_sum = torch.zeros_like(center)
        pairs = cfg["joint"]["dino_pair_chunk"]
        for chunk_index, (a, b, w) in enumerate(
            zip(v1.split(pairs), v2.split(pairs), weight.split(pairs))
        ):
            packed = torch.cat([a, b])
            with autocast(device):
                with torch.no_grad():
                    rgb = (
                        packed.expand(-1, 3, -1, -1) - model.encoder.image_mean
                    ) / model.encoder.image_std
                    teacher_tokens = teacher["backbone"](
                        pixel_values=rgb
                    ).last_hidden_state
                    t = teacher["head"](teacher_tokens[:, 0])
                s = model.dino_head(model.encoder.encode_slices(packed))
                (per, targets, entropy) = dino_cross_view(
                    s.reshape(2, len(a), -1),
                    t.reshape(2, len(a), -1),
                    center,
                    cfg["joint"]["student_temperature"],
                    cfg["joint"]["teacher_temperature"],
                )
                dl = (per * w).sum()
            (cfg["joint"]["dino_weight"] * ramp * dl).backward()
            dino_total += dl.detach()
            entropy_total += (entropy * w).sum().detach()
            center_sum += (t.detach().reshape(2, len(a), -1).mean(0) * w[:, None]).sum(
                0, keepdim=True
            )
            prob_sum += (targets.mean(0) * w[:, None]).sum(0, keepdim=True)
            if ibot_enabled:
                start = chunk_index * pairs
                stop = start + len(a)
                coverage = torch.cat([coverage1[start:stop], coverage2[start:stop]])
                keys = [key + ":view0" for key in view_keys[start:stop]] + [
                    key + ":view1" for key in view_keys[start:stop]
                ]
                (masks, valid) = patch_masks(
                    coverage, model.encoder.backbone.config.patch_size, keys, cfg, step
                )
                ibot_accumulator.backward(
                    model,
                    teacher,
                    packed,
                    teacher_tokens,
                    masks,
                    valid,
                    torch.cat([w, w]) * 0.5,
                    cfg,
                    ramp,
                )
    if dist.is_initialized():
        for v in (center_sum, prob_sum, dino_total, entropy_total):
            dist.all_reduce(v)
            v.div_(dist.get_world_size())
    with torch.no_grad():
        center.lerp_(center_sum, 1 - cfg["joint"]["center_momentum"])
    metrics.update(
        dino=dino_total,
        teacher_entropy=entropy_total,
        teacher_batch_entropy=-(prob_sum * prob_sum.clamp_min(1e-12).log()).sum(),
        center_norm=center.norm(),
        ramp=ramp,
        local_slices=sum(
            (len(e["pixels"]) for s in batch for e in s["images"].values())
        ),
    )
    metrics["loss"] = (
        metrics["structure"]
        + cfg["joint"]["clip_weight"] * ramp * metrics["clip"]
        + cfg["joint"]["dino_weight"] * ramp * dino_total
        + metrics.get("modality_loss", 0.0)
    )
    if ibot_enabled:
        metrics.update(ibot_accumulator.finish(model, cfg))
        metrics["loss"] += cfg["ibot"]["weight"] * ramp * metrics["ibot"]
    return {k: float(v) for (k, v) in metrics.items()}


def optimizer_groups(model, cfg):
    groups = {}
    n = len(model.encoder.backbone.encoder.layer)
    j = cfg["joint"]
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder.backbone."):
            if ".encoder.layer." in name:
                layer = int(name.split(".encoder.layer.")[1].split(".")[0]) + 1
            elif ".layernorm." in name:
                layer = n
            else:
                layer = 0
            lr = j["lr_backbone"] * j["layer_decay"] ** (n - layer)
        elif name.startswith("text_model."):
            lr = j["lr_text"]
        else:
            lr = j["lr_heads"]
        decay = cfg["training"]["weight_decay"] if p.ndim > 1 else 0.0
        groups.setdefault((lr, decay), []).append(p)
    return [
        {"params": v, "lr": lr, "initial_lr": lr, "weight_decay": decay}
        for ((lr, decay), v) in groups.items()
    ]

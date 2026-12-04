import hashlib
import math
import torch
import torch.distributed as dist
from torch.nn import functional as F
from .train import autocast


def validate_ibot(cfg):
    c = cfg.get("ibot", {})
    if not c.get("enabled", False):
        return
    if c.get("version") != "same_view_patch_v1":
        raise ValueError("Unknown iBOT protocol")
    if cfg["model"]["architecture"] != "fused_dinov2":
        raise ValueError("iBOT v1 requires the fused encoder")
    (lo, hi) = c["mask_ratio"]
    if not 0 < lo <= hi < 1 or not 0 < c["mask_probability"] <= 1:
        raise ValueError("Invalid iBOT mask sampling")
    if not 0 < c["coverage_threshold"] <= 1 or c["weight"] <= 0:
        raise ValueError("Invalid iBOT coverage or weight")
    if c["student_temperature"] <= 0 or c["teacher_temperature"] <= 0:
        raise ValueError("iBOT temperatures must be positive")
    if not 0 <= c["center_momentum"] < 1:
        raise ValueError("Invalid iBOT center momentum")
    if min(c["prototypes"], c["image_chunk"], c["token_chunk"]) < 1:
        raise ValueError("Invalid iBOT dimensions or chunks")


def patch_masks(coverage, patch_size, keys, cfg, step):
    c = cfg["ibot"]
    valid = F.avg_pool2d(coverage.float(), patch_size, patch_size)[:, 0]
    valid = valid >= c["coverage_threshold"]
    cpu = valid.cpu()
    masks = torch.zeros_like(cpu)
    (h, w) = cpu.shape[-2:]
    if len(keys) != len(cpu):
        raise ValueError("iBOT view keys do not match image order")
    for i, key in enumerate(keys):
        seed = int.from_bytes(
            hashlib.sha256(
                f"{cfg['seed']}:{step}:{key}:ibot-block-mask-v1".encode()
            ).digest()[:8],
            "little",
        )
        g = torch.Generator().manual_seed(seed % (2**63 - 1))
        n = int(cpu[i].sum())
        if n < 2 or torch.rand((), generator=g).item() >= c["mask_probability"]:
            continue
        (lo, hi) = c["mask_ratio"]
        ratio = lo + (hi - lo) * torch.rand((), generator=g).item()
        target = min(n - 1, max(1, int(n * ratio)))
        for _ in range(100):
            remaining = target - int(masks[i].sum())
            if remaining <= 0:
                break
            area = 1 + torch.rand((), generator=g).item() * max(0, remaining - 1)
            aspect = math.exp(
                (2 * torch.rand((), generator=g).item() - 1) * math.log(1 / 0.3)
            )
            bh = min(h, max(1, round(math.sqrt(area * aspect))))
            bw = min(w, max(1, round(math.sqrt(area / aspect))))
            top = int(torch.randint(h - bh + 1, (), generator=g))
            left = int(torch.randint(w - bw + 1, (), generator=g))
            add = torch.zeros_like(cpu[i])
            add[top : top + bh, left : left + bw] = True
            add &= cpu[i] & ~masks[i]
            count = int(add.sum())
            if 0 < count <= remaining:
                masks[i] |= add
        remaining = target - int(masks[i].sum())
        if remaining:
            choices = (cpu[i] & ~masks[i]).flatten().nonzero().flatten()
            choices = choices[torch.randperm(len(choices), generator=g)[:remaining]]
            masks[i].view(-1)[choices] = True
    return (masks.flatten(1).to(coverage.device), valid.flatten(1))


def patch_weights(masks, view_weights):
    count = masks.sum(-1)
    return (view_weights / count.clamp_min(1))[:, None].expand_as(masks)[masks]


def patch_cross_entropy(student, teacher, center, student_temp, teacher_temp):
    target = F.softmax((teacher.detach().float() - center.detach()) / teacher_temp, -1)
    loss = -(target * F.log_softmax(student.float() / student_temp, -1)).sum(-1)
    entropy = -(target * target.clamp_min(1e-12).log()).sum(-1)
    return (loss, target, entropy)


class PatchAccumulator:

    def __init__(self, model):
        self.center_sum = torch.zeros_like(model.ibot_center)
        self.prob_sum = torch.zeros_like(model.ibot_center)
        self.scalars = model.ibot_center.new_zeros(7)

    def backward(
        self,
        model,
        teacher,
        pixels,
        teacher_tokens,
        masks,
        valid,
        view_weights,
        cfg,
        ramp,
    ):
        c = cfg["ibot"]
        active = masks.any(-1)
        self.scalars[3] += masks.sum()
        self.scalars[4] += valid.sum()
        self.scalars[5] += active.sum()
        self.scalars[6] += len(masks)
        selected = active.nonzero().flatten()
        if not len(selected):
            (sum((p.sum() for p in model.ibot_head.parameters())) * 0).backward()
            return
        self.scalars[2] += view_weights[active].sum()
        for indices in selected.split(c["image_chunk"]):
            mask = masks[indices]
            with autocast(pixels.device):
                rgb = (
                    pixels[indices].expand(-1, 3, -1, -1) - model.encoder.image_mean
                ) / model.encoder.image_std
                tokens = model.encoder.backbone(
                    pixel_values=rgb, bool_masked_pos=mask
                ).last_hidden_state[:, 1:]
                features = tokens[mask]
            targets = teacher_tokens[indices, 1:][mask].detach()
            weights = patch_weights(mask, view_weights[indices])
            leaf = features.detach().requires_grad_()
            for a, b, weight in zip(
                leaf.split(c["token_chunk"]),
                targets.split(c["token_chunk"]),
                weights.split(c["token_chunk"]),
            ):
                with autocast(pixels.device):
                    s = model.ibot_head(a)
                    with torch.no_grad():
                        t = teacher["ibot_head"](b)
                    (per, probabilities, entropy) = patch_cross_entropy(
                        s,
                        t,
                        model.ibot_center,
                        c["student_temperature"],
                        c["teacher_temperature"],
                    )
                    loss = (per * weight).sum()
                (c["weight"] * ramp * loss).backward()
                with torch.no_grad():
                    self.scalars[0] += loss.detach()
                    self.scalars[1] += (entropy * weight).sum()
                    self.center_sum += (t.float() * weight[:, None]).sum(
                        0, keepdim=True
                    )
                    self.prob_sum += (probabilities * weight[:, None]).sum(
                        0, keepdim=True
                    )
            features.backward(leaf.grad)

    @torch.no_grad()
    def finish(self, model, cfg):
        if dist.is_initialized():
            for value in (self.scalars, self.center_sum, self.prob_sum):
                dist.all_reduce(value)
            self.scalars[:3] /= dist.get_world_size()
            self.center_sum /= dist.get_world_size()
            self.prob_sum /= dist.get_world_size()
        total = self.scalars[2]
        if total > 0:
            model.ibot_center.lerp_(
                self.center_sum / total, 1 - cfg["ibot"]["center_momentum"]
            )
        probability = self.prob_sum / total.clamp_min(1e-12)
        return {
            "ibot": self.scalars[0],
            "ibot_teacher_entropy": self.scalars[1] / total.clamp_min(1e-12),
            "ibot_batch_entropy": -(
                probability * probability.clamp_min(1e-12).log()
            ).sum(),
            "ibot_active_view_weight": total,
            "ibot_masked_patches": self.scalars[3],
            "ibot_masked_fraction": self.scalars[3] / self.scalars[4].clamp_min(1),
            "ibot_active_view_fraction": self.scalars[5] / self.scalars[6].clamp_min(1),
            "ibot_center_norm": model.ibot_center.norm(),
        }

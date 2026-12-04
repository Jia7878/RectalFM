import math
from contextlib import nullcontext
import torch
import torch.distributed as dist
from .joint import (
    seeded_generator,
    uniform,
    rotate_full_fov,
    intensity,
    auxiliary_views,
    dino_cross_view,
    aggregate_features,
    global_objective,
)
from .train import move_images, autocast, rng_state, restore_rng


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
            "spatial_coverage": mask,
        }
    return out


def query_fusion_step(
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
    pixel_masks = torch.cat([e["spatial_coverage"] for x in images for e in x.values()])
    chunk = cfg["slice_chunk"]
    rngs = []
    features = []
    with torch.no_grad(), autocast(device):
        for p, mask in zip(pixels.split(chunk), pixel_masks.split(chunk)):
            rngs.append(rng_state())
            features.append(model.encoder.encode_main_slices(p, mask))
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
        for p, mask, grad, state in zip(
            pixels.split(chunk),
            pixel_masks.split(chunk),
            feature_grad.split(chunk),
            rngs,
        ):
            restore_rng(state)
            with autocast(device):
                output = model.encoder.encode_main_slices(p, mask)
            output.backward(grad)
        restore_rng(after)
        del feature_grad, pixels, pixel_masks, images, output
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

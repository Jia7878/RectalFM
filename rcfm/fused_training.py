import torch
from .joint import global_objective, seeded_generator
from .losses import gather_tensor

DROPOUT = {
    "enabled": True,
    "sampling": "uniform_nonempty_deletions_v1",
    "required": "t2_ax",
}
SELECTION = {
    "mode": "fused_full_drop_v1",
    "full_weight": 0.5,
    "drop_weight": 0.5,
    "drop_seed": 42,
    "drop_step": 0,
    "sampling": "uniform_nonempty_deletions_v1",
}


def sample_keeps(images, rows, seed, step, purpose="fused-modality-drop-v1"):
    keeps = []
    for image, row in zip(images, rows):
        if "t2_ax" not in image:
            raise ValueError("Axial T2 is required")
        optional = sorted(set(image) - {"t2_ax"})
        if not optional:
            keeps.append(set(image))
            continue
        g = seeded_generator("cpu", seed, step, row["id"], purpose)
        bits = int(torch.randint(1, 1 << len(optional), (), generator=g))
        keeps.append(
            set(image) - {m for (j, m) in enumerate(optional) if bits & 1 << j}
        )
    return keeps


def dual_view_objective(model, full, subset, rows, clip_weight, images, keeps):
    text = model.encode_text([r["text"] for r in rows]) if clip_weight != 0 else None
    (a, ma) = global_objective(model, full, rows, clip_weight, text_features=text)
    (b, mb) = global_objective(model, subset, rows, clip_weight, text_features=text)
    metrics = {
        key: (ma[key] + mb[key]) * 0.5
        for key in ("structure", "clip", "valid_negatives")
    }
    metrics.update({"full_" + k: ma[k] for k in ("structure", "clip")})
    metrics.update({"drop_" + k: mb[k] for k in ("structure", "clip")})
    metrics.update(
        global_batch=ma["global_batch"], full_loss=a.detach(), drop_loss=b.detach()
    )
    dropped = torch.tensor(
        [len(k) < len(x) for (k, x) in zip(keeps, images)],
        device=full.device,
        dtype=torch.float32,
    )
    metrics["dropped_fraction"] = gather_tensor(dropped, False).mean()
    return ((a + b) * 0.5, metrics)

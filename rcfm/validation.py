import torch

from .fused_training import SELECTION, dual_view_objective, sample_keeps
from .train import autocast, move_images


@torch.no_grad()
def validate(model, loader, cfg, device):
    if cfg["checkpoint_selection"] != SELECTION:
        raise ValueError("Unsupported checkpoint selection policy")
    model.eval()
    totals, count = {}, 0
    policy = cfg["checkpoint_selection"]
    for batch in loader:
        images = [move_images(sample, device) for sample in batch]
        rows = [sample["row"] for sample in batch]
        with autocast(device):
            keeps = sample_keeps(
                images,
                rows,
                policy["drop_seed"],
                policy["drop_step"],
                purpose="fused-validation-drop-v1",
            )
            full, subset = model(images, keeps)
            loss, metrics = dual_view_objective(
                model, full, subset, rows, cfg["joint"]["clip_weight"], images, keeps
            )
        n = metrics["global_batch"]
        count += n
        for key, value in {"loss": loss, **metrics}.items():
            if key != "global_batch":
                totals[key] = totals.get(key, 0.0) + float(value) * n
    if count == 0:
        raise ValueError("Validation requires at least one examination")
    return {key: value / count for key, value in totals.items()}

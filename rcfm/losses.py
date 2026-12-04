from __future__ import annotations
import torch
from torch.nn import functional as F
import torch.distributed as dist


def labels_tensor(rows, key, device):
    values = [r.get("labels", {}).get(key) for r in rows]
    return torch.tensor([v if v is not None else -1 for v in values], device=device)


def structure_loss(model, z, rows):
    (classes, regression) = model.structured(z)
    parts = []
    for k, logits in classes.items():
        target = labels_tensor(rows, k, z.device).long()
        valid = target >= 0
        if valid.any():
            if k in ("organ_invasion", "emvi", "mesorectal_nodes", "mrf"):
                parts.append(
                    F.binary_cross_entropy_with_logits(
                        (logits[:, 1] - logits[:, 0])[valid].float(),
                        target[valid].float(),
                    )
                )
            else:
                parts.append(F.cross_entropy(logits[valid].float(), target[valid]))
    for k, prediction in regression.items():
        target = labels_tensor(rows, k, z.device).float()
        valid = target >= 0
        if valid.any():
            parts.append(
                F.smooth_l1_loss(prediction[valid].float(), target[valid] / 100.0)
            )
    return torch.stack(parts).mean() if parts else z.sum() * 0


def gather_tensor(x, gradient=True):
    if not dist.is_initialized():
        return x
    if gradient:
        from torch.distributed.nn.functional import all_gather

        return torch.cat(all_gather(x))
    items = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(items, x)
    return torch.cat(items)


def gather_objects(values):
    if not dist.is_initialized():
        return values
    out = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(out, values)
    return [x for group in out for x in group]

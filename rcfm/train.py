import random
import numpy as np
import torch


def move_images(sample, device):
    return {
        k: (
            {name: t.to(device, non_blocking=True) for (name, t) in v.items()}
            if isinstance(v, dict)
            else v.to(device, non_blocking=True)
        )
        for (k, v) in sample["images"].items()
    }


def autocast(device):
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])

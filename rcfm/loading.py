import copy
import json
from pathlib import Path

import torch

from .query_fusion import QueryFusionEncoder


def backbone_config(cfg):
    return copy.deepcopy(
        cfg["model"].get("backbone_config")
        or cfg["model"].get("test_backbone_config")
        or json.loads(Path(__file__).with_name("dinov2_config.json").read_text())
    )


def load_model(checkpoint, device="cpu", config=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    cfg = config if config is not None else payload.get("config")
    if cfg is None:
        raise ValueError("An encoder state dictionary requires its model configuration")
    if isinstance(cfg, (str, Path)):
        cfg = json.loads(Path(cfg).read_text())
    cfg = copy.deepcopy(cfg)
    cfg["model"].update(random_init=True, backbone_config=backbone_config(cfg))
    cfg["model"]["gradient_checkpointing"] = False
    state = payload.get("model", payload.get("state_dict", payload))
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if any(k.startswith("encoder.") for k in state):
        state = {
            k.removeprefix("encoder."): v
            for k, v in state.items()
            if k.startswith("encoder.")
        }
    model = QueryFusionEncoder(cfg)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)

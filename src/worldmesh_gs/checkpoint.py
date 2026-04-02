from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch


def parameter_dict_from_checkpoint(path: Path, device: torch.device) -> torch.nn.ParameterDict:
    """Load Gaussian tensors from a training checkpoint (supports post-densification N)."""
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    if "params" not in blob:
        raise KeyError(f"Checkpoint {path} has no 'params' group")
    return torch.nn.ParameterDict(
        {k: torch.nn.Parameter(v.to(device).clone(), requires_grad=False) for k, v in blob["params"].items()}
    )


def save_training_checkpoint(
    path: Path,
    step: int,
    params: torch.nn.ParameterDict,
    optimizers: Dict[str, torch.optim.Optimizer],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "step": step,
        "params": {k: v.detach().cpu().clone() for k, v in params.items()},
        "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
    }
    torch.save(blob, path)


def load_training_checkpoint(
    path: Path,
    params: torch.nn.ParameterDict,
    optimizers: Optional[Dict[str, torch.optim.Optimizer]],
    device: torch.device,
) -> int:
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    for k, v in blob["params"].items():
        params[k].data.copy_(v.to(device))
    if optimizers is not None and "optimizers" in blob:
        for k, opt in optimizers.items():
            if k in blob["optimizers"]:
                opt.load_state_dict(blob["optimizers"][k])
    return int(blob.get("step", 0))


def load_params_only(path: Path, params: torch.nn.ParameterDict, device: torch.device) -> None:
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    for k, v in blob["params"].items():
        params[k].data.copy_(v.to(device))


def load_checkpoint_blob(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def resume_trainable_state(
    path: Path, device: torch.device
) -> tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer], int]:
    """Rebuild trainable params + optimizers from checkpoint (any Gaussian count)."""
    blob = load_checkpoint_blob(path, device)
    params = torch.nn.ParameterDict(
        {
            k: torch.nn.Parameter(v.to(device).clone(), requires_grad=True)
            for k, v in blob["params"].items()
        }
    )
    from worldmesh_gs.optimizers import build_optimizers

    optimizers = build_optimizers(params)
    if "optimizers" in blob:
        for k, opt in optimizers.items():
            if k in blob["optimizers"]:
                opt.load_state_dict(blob["optimizers"][k])
    start = int(blob.get("step", -1)) + 1
    return params, optimizers, start

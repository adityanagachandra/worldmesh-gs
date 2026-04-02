"""Torch tensors for gsplat from cameras.json entries."""

from __future__ import annotations

from typing import Any

import torch

from worldmesh_gs.utils import intrinsics_to_K


def viewmat_and_K(
    cam: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World-to-camera 4x4 and 3x3 intrinsics (OpenCV / gsplat convention)."""
    R = torch.tensor(cam["R"], device=device, dtype=dtype)
    t = torch.tensor(cam["t"], device=device, dtype=dtype).reshape(3)
    viewmat = torch.eye(4, device=device, dtype=dtype)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = t
    K_np = intrinsics_to_K(cam)
    K = torch.tensor(K_np, device=device, dtype=dtype)
    return viewmat, K

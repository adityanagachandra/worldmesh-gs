"""Gaussian parameter container and PLY-based initialization (SPEC Stage 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData


def load_vertices_from_ply(path: Path | str) -> np.ndarray:
    ply = PlyData.read(str(path))
    v = ply["vertex"].data
    pts = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    return pts


def init_gaussians_from_ply(
    ply_path: Path | str,
    device: torch.device,
) -> torch.nn.ParameterDict:
    """One Gaussian per PLY vertex; SH degree 3 → 16 coefficients per channel."""
    pts = load_vertices_from_ply(ply_path)
    n = pts.shape[0]
    means = torch.from_numpy(pts).to(device=device, dtype=torch.float32)
    scales = torch.full((n, 3), -4.0, device=device, dtype=torch.float32)
    quats = torch.zeros((n, 4), device=device, dtype=torch.float32)
    quats[:, 0] = 1.0
    opacities = torch.zeros((n,), device=device, dtype=torch.float32)
    sh = torch.zeros((n, 16, 3), device=device, dtype=torch.float32)
    sh[:, 0, :] = 0.5

    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means, requires_grad=True),
            "scales": torch.nn.Parameter(scales, requires_grad=True),
            "quats": torch.nn.Parameter(quats, requires_grad=True),
            "opacities": torch.nn.Parameter(opacities, requires_grad=True),
            "sh": torch.nn.Parameter(sh, requires_grad=True),
        }
    )


def prepare_raster_inputs(params: torch.nn.ParameterDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quaternion normalize, clamp+log scales → exp; sigmoid opacities for rasterizer."""
    quats_norm = torch.nn.functional.normalize(params["quats"], dim=-1)
    scales_clamped = torch.clamp(params["scales"], min=-10.0, max=2.0)
    scales_exp = torch.exp(scales_clamped)
    opas = torch.sigmoid(params["opacities"])
    return quats_norm, scales_exp, opas, params["sh"]

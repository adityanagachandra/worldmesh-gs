"""Single-view rasterization wrapper (gsplat, RGB+D)."""

from __future__ import annotations

import torch
from gsplat import rasterization

from worldmesh_gs.gaussian_model import prepare_raster_inputs


def render_rgbd(
    params: torch.nn.ParameterDict,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int = 3,
    packed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    viewmat: (4, 4) world-to-camera
    K: (3, 3) intrinsics
    Returns:
        rgb: (H, W, 3), depth: (H, W), meta from gsplat
    """
    quats, scales, opas, sh = prepare_raster_inputs(params)
    viewmats = viewmat.unsqueeze(0)
    Ks = K.unsqueeze(0)
    renders, alphas, meta = rasterization(
        means=params["means"],
        quats=quats,
        scales=scales,
        opacities=opas,
        colors=sh,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode="RGB+D",
        packed=packed,
    )
    # renders: (C, H, W, D) with D=4 for RGB+D
    img = renders[0]
    rgb = img[..., :3]
    depth = img[..., 3]
    return rgb, depth, meta

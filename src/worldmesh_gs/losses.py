"""Photometric + depth losses (SPEC Stage 3)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from kornia.losses import ssim_loss


def total_loss(
    pred_rgb: torch.Tensor,
    pred_depth: torch.Tensor,
    gt_rgb: torch.Tensor,
    gt_depth: torch.Tensor,
    lambda_s: float = 0.2,
    lambda_d: float = 0.7,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    pred_rgb, gt_rgb: (H, W, 3) in [0, 1]
    pred_depth, gt_depth: (H, W) meters
    """
    l1 = (pred_rgb - gt_rgb).abs().mean()
    p = pred_rgb.permute(2, 0, 1).unsqueeze(0)
    g = gt_rgb.permute(2, 0, 1).unsqueeze(0)
    dssim = ssim_loss(p, g, window_size=11)

    mask = gt_depth > 0.01
    if mask.any():
        depth_term = (pred_depth[mask] - gt_depth[mask]).abs().mean()
    else:
        depth_term = torch.zeros((), device=pred_rgb.device, dtype=pred_rgb.dtype)

    depth_loss_weighted = lambda_d * depth_term
    total = (1.0 - lambda_s) * l1 + lambda_s * dssim + depth_loss_weighted
    parts = {
        "l1": l1.detach(),
        "dssim": dssim.detach(),
        "depth": depth_term.detach(),
        "total": total,
    }
    return total, parts


def psnr(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """pred/gt: (H, W, 3)."""
    mse = F.mse_loss(pred_rgb, gt_rgb).clamp_min(1e-10)
    return 10.0 * torch.log10((max_val**2) / mse)

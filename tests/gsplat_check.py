"""Detect whether gsplat CUDA rasterization actually works (prebuilt wheel vs JIT)."""

from __future__ import annotations

import torch

_gsplat_cuda_ok: bool | None = None


def gsplat_rasterization_available() -> bool:
    global _gsplat_cuda_ok
    if _gsplat_cuda_ok is not None:
        return _gsplat_cuda_ok
    if not torch.cuda.is_available():
        _gsplat_cuda_ok = False
        return False
    try:
        from gsplat import rasterization

        N = 4
        means = torch.randn(N, 3, device="cuda", dtype=torch.float32) * 0.01
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device="cuda", dtype=torch.float32)
        scales = torch.ones(N, 3, device="cuda", dtype=torch.float32) * 0.02
        opacities = torch.sigmoid(torch.zeros(N, device="cuda", dtype=torch.float32))
        colors = torch.zeros(N, 16, 3, device="cuda", dtype=torch.float32)
        colors[:, 0, :] = 0.5
        viewmats = torch.eye(4, device="cuda", dtype=torch.float32).unsqueeze(0)
        Ks = torch.tensor([[[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]]], device="cuda", dtype=torch.float32)
        renders, _a, _m = rasterization(
            means,
            quats,
            scales,
            opacities,
            colors,
            viewmats,
            Ks,
            64,
            64,
            sh_degree=3,
            packed=False,
            render_mode="RGB+D",
        )
        _gsplat_cuda_ok = bool(renders.numel() > 0)
    except Exception:
        _gsplat_cuda_ok = False
    return _gsplat_cuda_ok

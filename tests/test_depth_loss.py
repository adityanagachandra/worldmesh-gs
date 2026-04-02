"""Stage 3: depth + photometric loss decreases on a synthetic plane."""

from __future__ import annotations

import unittest

import torch

from gsplat_check import gsplat_rasterization_available
from worldmesh_gs.cameras import viewmat_and_K
from worldmesh_gs.gaussian_model import prepare_raster_inputs
from worldmesh_gs.losses import total_loss
from worldmesh_gs.optimizers import build_optimizers
from gsplat import rasterization


@unittest.skipUnless(gsplat_rasterization_available(), "gsplat CUDA rasterization not available")
class TestDepthLoss(unittest.TestCase):
    def test_plane_optimization(self) -> None:
        device = torch.device("cuda")
        w, h = 256, 256
        fx = fy = 128.0
        cx, cy = w / 2.0, h / 2.0
        cam = {
            "id": 0,
            "width": w,
            "height": h,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "t": [0.0, 0.0, 0.0],
        }
        viewmat, K = viewmat_and_K(cam, device=device)

        gt_depth = torch.zeros(h, w, device=device, dtype=torch.float32)
        border = 8
        gt_depth[border:-border, border:-border] = 2.0
        gt_rgb = torch.full((h, w, 3), 0.45, device=device, dtype=torch.float32)

        n = 800
        means = torch.stack(
            [
                (torch.rand(n, device=device) - 0.5) * 0.35,
                (torch.rand(n, device=device) - 0.5) * 0.35,
                2.0 + (torch.rand(n, device=device) - 0.5) * 0.08,
            ],
            dim=1,
        )

        scales = torch.full((n, 3), -3.5, device=device, requires_grad=True)
        quats_data = torch.zeros(n, 4, device=device, dtype=torch.float32)
        quats_data[:, 0] = 1.0
        quats = torch.nn.Parameter(quats_data, requires_grad=True)
        opacities = torch.full((n,), 2.0, device=device, requires_grad=True)
        sh = torch.zeros(n, 16, 3, device=device, requires_grad=True)
        sh[:, 0, :] = 0.45

        params = torch.nn.ParameterDict(
            {
                "means": torch.nn.Parameter(means, requires_grad=True),
                "scales": torch.nn.Parameter(scales, requires_grad=True),
                "quats": torch.nn.Parameter(quats, requires_grad=True),
                "opacities": torch.nn.Parameter(opacities, requires_grad=True),
                "sh": torch.nn.Parameter(sh, requires_grad=True),
            }
        )
        optimizers = build_optimizers(params)

        depth_losses: list[float] = []
        photo_losses: list[float] = []
        means_grad_ok = False

        for _ in range(120):
            qu, sc, op, shc = prepare_raster_inputs(params)
            renders, _alphas, _meta = rasterization(
                means=params["means"],
                quats=qu,
                scales=sc,
                opacities=op,
                colors=shc,
                viewmats=viewmat.unsqueeze(0),
                Ks=K.unsqueeze(0),
                width=w,
                height=h,
                sh_degree=3,
                render_mode="RGB+D",
                packed=False,
            )
            img = renders[0]
            rgb = img[..., :3]
            depth = img[..., 3]
            loss, parts = total_loss(rgb, depth, gt_rgb, gt_depth)
            self.assertFalse(torch.isnan(loss))
            mask = gt_depth > 0.01
            depth_losses.append(float((depth[mask] - gt_depth[mask]).abs().mean().detach().cpu()))
            photo_losses.append(float((rgb - gt_rgb).abs().mean().detach().cpu()))

            loss.backward()
            g = params["means"].grad
            if g is not None and float(g.abs().sum()) > 0.0:
                means_grad_ok = True
            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)

        self.assertGreater(depth_losses[0], 0.05)
        self.assertLess(depth_losses[-1], 0.05)
        self.assertLess(photo_losses[-1], photo_losses[0])
        self.assertTrue(means_grad_ok)


if __name__ == "__main__":
    unittest.main()

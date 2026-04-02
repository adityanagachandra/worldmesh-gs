"""Stage 7: full training PSNR (opt-in — requires real data + long run)."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
import torch

from gsplat_check import gsplat_rasterization_available
from worldmesh_gs.cameras import viewmat_and_K
from worldmesh_gs.checkpoint import parameter_dict_from_checkpoint
from worldmesh_gs.losses import psnr
from worldmesh_gs.render import render_rgbd
from worldmesh_gs.train import train
from worldmesh_gs.utils import load_cameras_json, load_image_rgb01


@unittest.skipUnless(os.environ.get("WMGS_E2E") == "1", "Set WMGS_E2E=1 to run 30k training + PSNR test")
@unittest.skipUnless(gsplat_rasterization_available(), "gsplat CUDA rasterization not available")
class TestRenderQuality(unittest.TestCase):
    def test_psnr_after_training(self) -> None:
        data_dir = Path("data")
        if not (data_dir / "cameras.json").is_file():
            self.skipTest("Populate data/ with images, depths, and cameras.json")

        device = torch.device("cuda")
        train(data_dir=data_dir, n_iters=30000, checkpoint_every=10000, seed=0)

        ckpt = Path("checkpoints/ckpt_latest.pt")
        self.assertTrue(ckpt.is_file())
        params = parameter_dict_from_checkpoint(ckpt, device=device)

        cameras = load_cameras_json(data_dir / "cameras.json")
        psnrs: list[float] = []
        for cam in cameras:
            cid = int(cam["id"])
            w, h = int(cam["width"]), int(cam["height"])
            gt = torch.from_numpy(load_image_rgb01(data_dir / "images" / f"{cid:04d}.png")).to(device)
            viewmat, K = viewmat_and_K(cam, device=device)
            with torch.no_grad():
                rgb, _d, _ = render_rgbd(params, viewmat, K, w, h, sh_degree=3, packed=False)
            p = float(psnr(rgb, gt).cpu())
            psnrs.append(p)

        mean_p = float(np.mean(psnrs))
        self.assertGreater(mean_p, 22.0)
        self.assertGreater(min(psnrs), 15.0)

        n = params["means"].shape[0]
        self.assertGreaterEqual(n, 100_000)
        self.assertLessEqual(n, 2_000_000)


if __name__ == "__main__":
    unittest.main()

"""Stages 4–6: short training run, densification, numerical stability."""

from __future__ import annotations

import random
import unittest
from pathlib import Path

import numpy as np
import torch

from gsplat_check import gsplat_rasterization_available
from helpers_synthetic import write_synthetic_room
from worldmesh_gs.init_pointcloud import build_point_cloud
from worldmesh_gs.gaussian_model import init_gaussians_from_ply
from worldmesh_gs.train import build_optimizers, build_strategy, run_training_step
from worldmesh_gs.utils import load_cameras_json, scene_scale_from_points


@unittest.skipUnless(gsplat_rasterization_available(), "gsplat CUDA rasterization not available")
class TestTrainingStability(unittest.TestCase):
    def test_1500_iters(self) -> None:
        root = Path(__file__).resolve().parent / "_tmp_stability"
        if root.exists():
            import shutil

            shutil.rmtree(root)
        write_synthetic_room(root, width=128, height=128, n_cams=4)
        ply = root / "point_cloud.ply"
        build_point_cloud(root / "cameras.json", root / "depth_maps", ply, voxel_size=0.03)

        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)
        params = init_gaussians_from_ply(ply, device=device)
        n0 = params["means"].shape[0]
        optimizers = build_optimizers(params)
        strategy = build_strategy()
        strategy.check_sanity(params, optimizers)
        scene_scale = scene_scale_from_points(params["means"].detach().cpu().numpy())
        strat_state = strategy.initialize_state(scene_scale=scene_scale)
        cameras = load_cameras_json(root / "cameras.json")
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)

        losses: list[float] = []
        counts: dict[int, int] = {}

        for step in range(1500):
            mem_before = torch.cuda.memory_allocated(device)
            cam = cameras[random.randint(0, len(cameras) - 1)]
            loss_s = run_training_step(
                step, cam, params, optimizers, strategy, strat_state, root / "images", root / "depth_maps", device
            )
            torch.cuda.synchronize(device)
            mem_after = torch.cuda.memory_allocated(device)
            if step < 500:
                self.assertLessEqual(
                    mem_after,
                    mem_before + (32 << 20),
                    msg="batch tensors should not persist on GPU before densification",
                )

            self.assertFalse(np.isnan(loss_s))
            self.assertFalse(np.isinf(loss_s))
            losses.append(loss_s)
            if step == 499:
                counts[500] = params["means"].shape[0]
            if step == 999:
                counts[1000] = params["means"].shape[0]
            if step == 1499:
                counts[1500] = params["means"].shape[0]

        self.assertEqual(counts[500], n0)
        self.assertGreater(counts[1000], int(n0 * 1.1))
        self.assertLess(counts[1500], 2_000_000)

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        self.assertLess(peak_gb, 20.0)

        early = sum(losses[:200]) / 200
        late = sum(losses[-200:]) / 200
        self.assertLess(late, early * 1.5)


if __name__ == "__main__":
    unittest.main()

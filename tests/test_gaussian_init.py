"""Stage 2: Gaussian parameters from PLY."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from worldmesh_gs.gaussian_model import init_gaussians_from_ply


class TestGaussianInit(unittest.TestCase):
    def test_shapes_and_values(self) -> None:
        dtype = [("x", "f4"), ("y", "f4"), ("z", "f4")]
        n = 200
        verts = np.empty(n, dtype=dtype)
        verts["x"] = np.random.randn(n).astype(np.float32)
        verts["y"] = np.random.randn(n).astype(np.float32)
        verts["z"] = np.random.randn(n).astype(np.float32)
        el = PlyElement.describe(verts, "vertex")
        ply_path = Path(__file__).resolve().parent / "_tiny.ply"
        PlyData([el], text=False).write(str(ply_path))

        device = torch.device("cpu")
        params = init_gaussians_from_ply(ply_path, device=device)
        self.assertEqual(tuple(params["means"].shape), (n, 3))
        self.assertEqual(tuple(params["scales"].shape), (n, 3))
        self.assertEqual(tuple(params["quats"].shape), (n, 4))
        self.assertEqual(tuple(params["opacities"].shape), (n,))
        self.assertEqual(tuple(params["sh"].shape), (n, 16, 3))

        for p in params.values():
            self.assertTrue(p.requires_grad)

        op = torch.sigmoid(params["opacities"])
        self.assertGreater(op.min().item(), 0.45)
        self.assertLess(op.max().item(), 0.55)

        qn = torch.nn.functional.normalize(params["quats"], dim=-1)
        self.assertLess((qn.norm(dim=-1) - 1.0).abs().max().item(), 1e-5)

        self.assertLess(abs(params["sh"][:, 0, :].mean().item() - 0.5), 1e-4)
        self.assertLess(params["sh"][:, 1:, :].abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()

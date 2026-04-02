"""Stage 1: PLY from depth back-projection."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from plyfile import PlyData

# conftest adds src to path
from helpers_synthetic import write_synthetic_room
from worldmesh_gs.init_pointcloud import build_point_cloud


class TestBackprojection(unittest.TestCase):
    def test_ply_quality(self) -> None:
        root = Path(__file__).resolve().parent / "_tmp_backproj"
        if root.exists():
            import shutil

            shutil.rmtree(root)
        write_synthetic_room(root, width=800, height=600, n_cams=4)
        out = root / "point_cloud.ply"
        n = build_point_cloud(root / "cameras.json", root / "depth_maps", out, voxel_size=0.018)
        self.assertTrue(out.is_file())
        self.assertGreater(n, 100_000)

        ply = PlyData.read(str(out))
        v = ply["vertex"].data
        pts = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
        self.assertFalse(np.any(np.isnan(pts)))
        self.assertFalse(np.any(np.isinf(pts)))

        span = pts.max(axis=0) - pts.min(axis=0)
        self.assertGreaterEqual(float(span[0]), 1.0)
        self.assertLessEqual(float(span[0]), 50.0)
        self.assertGreaterEqual(float(span[1]), 1.0)
        self.assertLessEqual(float(span[1]), 50.0)
        self.assertGreaterEqual(float(span[2]), 1.0)
        self.assertLessEqual(float(span[2]), 5.0)

        n2 = build_point_cloud(root / "cameras.json", root / "depth_maps", out, voxel_size=0.018)
        self.assertEqual(n, n2)


if __name__ == "__main__":
    unittest.main()

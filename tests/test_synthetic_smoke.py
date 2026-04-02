"""CPU smoke: synthetic generator + PLY init (no CUDA)."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path

from plyfile import PlyData

from worldmesh_gs.init_pointcloud import build_point_cloud
from worldmesh_gs.synthetic_scene import write_synthetic_room


class TestSyntheticPipeline(unittest.TestCase):
    def test_generate_and_pointcloud(self) -> None:
        root = Path(__file__).resolve().parent / "_tmp_synth_smoke"
        if root.exists():
            shutil.rmtree(root)
        write_synthetic_room(root, width=128, height=96, n_cams=3)
        self.assertTrue((root / "cameras.json").is_file())
        self.assertTrue((root / "images" / "0000.png").is_file())
        self.assertTrue((root / "depth_maps" / "0000.npy").is_file())

        out = root / "point_cloud.ply"
        n = build_point_cloud(root / "cameras.json", root / "depth_maps", out, voxel_size=0.05)
        self.assertGreater(n, 500)
        ply = PlyData.read(str(out))
        self.assertGreater(len(ply["vertex"].data), 500)


if __name__ == "__main__":
    unittest.main()

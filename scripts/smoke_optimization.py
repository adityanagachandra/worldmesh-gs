#!/usr/bin/env python3
"""
End-to-end smoke: synthetic data → point cloud → short 3DGS training loop (CUDA).

Usage (from repo root):
  python scripts/smoke_optimization.py
  python scripts/smoke_optimization.py --data-dir data/synthetic --iters 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch

from worldmesh_gs.init_pointcloud import build_point_cloud
from worldmesh_gs.synthetic_scene import write_synthetic_room
from worldmesh_gs.train import train


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetic data + init PLY + short train")
    ap.add_argument("--data-dir", type=Path, default=_REPO / "data" / "synthetic")
    ap.add_argument("--iters", type=int, default=120, help="Training iterations (default: 120)")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--n-cams", type=int, default=4)
    ap.add_argument("--voxel", type=float, default=0.04, help="Voxel size for PLY (smaller = more points)")
    ap.add_argument("--skip-generate", action="store_true", help="Assume data-dir already populated")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available; gsplat training needs a GPU.", file=sys.stderr)
        sys.exit(1)

    args.data_dir.mkdir(parents=True, exist_ok=True)
    cams = args.data_dir / "cameras.json"
    if not args.skip_generate or not cams.is_file():
        print("Generating synthetic scene...")
        write_synthetic_room(args.data_dir, width=args.width, height=args.height, n_cams=args.n_cams)

    ply = args.data_dir / "point_cloud.ply"
    print("Building point cloud...")
    n_pts = build_point_cloud(cams, args.data_dir / "depth_maps", ply, voxel_size=args.voxel)
    print(f"  {n_pts} points → {ply}")

    print(f"Training ({args.iters} iters)...")
    train(data_dir=args.data_dir, n_iters=args.iters, checkpoint_every=min(5000, max(args.iters, 1)), seed=0)
    print("Smoke OK: optimization loop finished.")


if __name__ == "__main__":
    main()

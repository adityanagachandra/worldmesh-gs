"""Stage 1: back-project depth maps to a merged, voxel-downsampled point cloud."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from worldmesh_gs.utils import (
    cam_to_world_Rt,
    load_cameras_json,
    load_depth_npy,
    voxel_downsample,
)


def backproject_depth_to_world(
    depth: np.ndarray,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    valid_min: float = 0.01,
) -> np.ndarray:
    """depth (H, W) meters; return (M, 3) world points for valid pixels."""
    h, w = depth.shape
    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    d = depth.astype(np.float64)
    mask = d > valid_min
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32)

    uu_m = uu[mask]
    vv_m = vv[mask]
    d_m = d[mask]

    xc = (uu_m - cx) * d_m / fx
    yc = (vv_m - cy) * d_m / fy
    zc = d_m
    p_cam = np.stack([xc, yc, zc], axis=1)

    R_cw, t_cw = cam_to_world_Rt(R_w2c, t_w2c)
    p_world = (R_cw @ p_cam.T).T + t_cw.reshape(1, 3)
    return p_world.astype(np.float32)


def write_ply(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    verts = np.empty(points.shape[0], dtype=dtype)
    verts["x"] = points[:, 0]
    verts["y"] = points[:, 1]
    verts["z"] = points[:, 2]
    el = PlyElement.describe(verts, "vertex")
    PlyData([el], text=False).write(str(path))


def build_point_cloud(
    cameras_path: Path,
    depth_dir: Path,
    output_ply: Path,
    voxel_size: float = 0.01,
) -> int:
    cams = load_cameras_json(cameras_path)
    chunks: list[np.ndarray] = []
    for cam in cams:
        cid = int(cam["id"])
        depth_path = depth_dir / f"{cid:04d}.npy"
        if not depth_path.is_file():
            raise FileNotFoundError(f"Missing depth map: {depth_path}")
        depth = load_depth_npy(depth_path)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64).reshape(3)
        fx, fy = float(cam["fx"]), float(cam["fy"])
        cx, cy = float(cam["cx"]), float(cam["cy"])
        pts = backproject_depth_to_world(depth, R, t, fx, fy, cx, cy)
        if pts.shape[0] > 0:
            chunks.append(pts)

    if not chunks:
        raise RuntimeError("No valid depth points; check depth maps and mask threshold")

    all_pts = np.concatenate(chunks, axis=0)
    ds = voxel_downsample(all_pts, voxel_size)
    write_ply(output_ply, ds)
    return int(ds.shape[0])


def main() -> None:
    p = argparse.ArgumentParser(description="Back-project depth maps to point_cloud.ply")
    p.add_argument("--cameras", type=Path, required=True, help="Path to cameras.json")
    p.add_argument("--depth_dir", type=Path, required=True, help="Directory of ####.npy depth maps")
    p.add_argument("--output", type=Path, default=Path("data/point_cloud.ply"))
    p.add_argument("--voxel_size", type=float, default=0.01)
    args = p.parse_args()
    n = build_point_cloud(args.cameras, args.depth_dir, args.output, args.voxel_size)
    print(f"Wrote {n} points to {args.output}")


if __name__ == "__main__":
    main()

"""Write a minimal multi-view RGB + depth dataset matching data/README.md layout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def write_synthetic_room(
    root: Path | str,
    width: int = 256,
    height: int = 256,
    n_cams: int = 4,
) -> None:
    """
    Cameras on a circle looking toward the origin; interior pixels have valid depth ramping with row.

    Matches cameras.json schema (OpenCV w2c). Creates images/####.png and depth_maps/####.npy.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    (root / "depth_maps").mkdir(exist_ok=True)

    fx = float(width) / (2.0 * np.tan(np.radians(30.0)))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0

    vv, uu = np.meshgrid(np.arange(height, dtype=np.int32), np.arange(width, dtype=np.int32), indexing="ij")
    border = max(3, min(width, height) // 64)
    interior = (uu >= border) & (uu < width - border) & (vv >= border) & (vv < height - border)

    cameras = []
    for i in range(n_cams):
        ang = 2.0 * np.pi * i / max(n_cams, 1)
        c, s = np.cos(ang), np.sin(ang)
        pos = np.array([3.5 * c, 0.8, 3.5 * s], dtype=np.float64)
        forward = -pos / np.linalg.norm(pos)
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        down = np.cross(right, forward)
        R = np.stack([right, down, forward], axis=0)
        t = -R @ pos

        cameras.append(
            {
                "id": i,
                "width": width,
                "height": height,
                "fx": float(fx),
                "fy": float(fy),
                "cx": float(cx),
                "cy": float(cy),
                "R": R.tolist(),
                "t": t.tolist(),
            }
        )

        depth = np.zeros((height, width), dtype=np.float32)
        depth[interior] = (1.2 + 2.3 * vv[interior].astype(np.float32) / float(max(height - 1, 1))).astype(
            np.float32
        )
        np.save(root / "depth_maps" / f"{i:04d}.npy", depth)

        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[interior] = np.array([200, 180, 160], dtype=np.uint8)
        Image.fromarray(rgb).save(root / "images" / f"{i:04d}.png")

    with open(root / "cameras.json", "w", encoding="utf-8") as f:
        json.dump(cameras, f, indent=2)

"""Camera I/O, image/depth loading, and geometry helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import torch
from PIL import Image


def load_cameras_json(path: Path | str) -> List[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("cameras.json must be a JSON array of camera objects")
    return sorted(data, key=lambda c: int(c["id"]))


def world_to_cam_4x4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4x4 world-to-camera (OpenCV) from R (3x3) and t (3,) with x_cam = R @ x_w + t."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def cam_to_world_Rt(R_w2c: np.ndarray, t_w2c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Invert w2c: R_cw = R^T, t_cw = -R^T @ t."""
    R = np.asarray(R_w2c, dtype=np.float64)
    t = np.asarray(t_w2c, dtype=np.float64).reshape(3)
    R_cw = R.T
    t_cw = -R_cw @ t
    return R_cw, t_cw


def intrinsics_to_K(cam: dict[str, Any]) -> np.ndarray:
    fx, fy = float(cam["fx"]), float(cam["fy"])
    cx, cy = float(cam["cx"]), float(cam["cy"])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K


def load_image_rgb01(path: Path | str) -> np.ndarray:
    arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
    return arr / 255.0


def load_depth_npy(path: Path | str) -> np.ndarray:
    d = np.load(path)
    if d.dtype != np.float32:
        d = d.astype(np.float32)
    return d


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Keep one point per occupied voxel (first occurrence after stable unique)."""
    if points.size == 0:
        return points
    q = np.floor(points / voxel_size).astype(np.int64)
    void_dt = np.dtype((np.void, q.dtype.itemsize * q.shape[1]))
    packed = np.ascontiguousarray(q).view(void_dt).ravel()
    _, idx = np.unique(packed, return_index=True)
    return points[idx]


def scene_scale_from_points(points: np.ndarray) -> float:
    """Diagonal of axis-aligned bounding box (for DefaultStrategy normalization)."""
    if points.size == 0:
        return 1.0
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    return max(diag, 1e-6)


def torch_gpu_memory_bytes() -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.memory_allocated()


def assert_no_training_images_on_gpu(before_bytes: int, after_bytes: int, tol: int = 1 << 20) -> None:
    """SPEC: no image tensors on GPU outside training step; allow small allocator noise."""
    if not torch.cuda.is_available():
        return
    if after_bytes > before_bytes + tol:
        raise AssertionError(
            f"GPU memory grew by {after_bytes - before_bytes} bytes after clearing batch tensors "
            f"(possible image tensor leak). before={before_bytes} after={after_bytes}"
        )

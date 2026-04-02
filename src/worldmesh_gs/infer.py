"""Load a checkpoint and render training views (inference / evaluation)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from worldmesh_gs.cameras import viewmat_and_K
from worldmesh_gs.checkpoint import parameter_dict_from_checkpoint
from worldmesh_gs.gaussian_model import init_gaussians_from_ply
from worldmesh_gs.render import render_rgbd
from worldmesh_gs.utils import load_cameras_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, default=Path("data"))
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ckpt_latest.pt"))
    ap.add_argument("--output_dir", type=Path, default=Path("renders"))
    ap.add_argument("--ply", type=Path, default=None, help="PLY for shape; overwritten by checkpoint")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Inference expects CUDA for gsplat.")

    if args.checkpoint.is_file():
        params = parameter_dict_from_checkpoint(args.checkpoint, device=device)
    else:
        ply = args.ply or (args.data_dir / "point_cloud.ply")
        if not ply.is_file():
            raise FileNotFoundError(f"No checkpoint and no PLY at {ply}")
        params = init_gaussians_from_ply(ply, device=device)
        print(f"Warning: no checkpoint at {args.checkpoint}, rendering PLY initialization only.")

    cameras = load_cameras_json(args.data_dir / "cameras.json")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    for cam in cameras:
        cid = int(cam["id"])
        w, h = int(cam["width"]), int(cam["height"])
        viewmat, K = viewmat_and_K(cam, device=device)
        with torch.no_grad():
            rgb, depth, _ = render_rgbd(params, viewmat, K, w, h, sh_degree=3, packed=False)
        rgb_u8 = (rgb.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        Image.fromarray(rgb_u8).save(out / f"{cid:04d}_rgb.png")
        d = depth.cpu().numpy()
        np.save(out / f"{cid:04d}_depth.npy", d.astype(np.float32))

    print(f"Wrote RGB/depth to {out}")


if __name__ == "__main__":
    main()

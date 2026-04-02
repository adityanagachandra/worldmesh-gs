"""Training loop: Adam groups, DefaultStrategy, RGB+D depth loss (SPEC Stages 4–6)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from gsplat import DefaultStrategy

from worldmesh_gs.cameras import viewmat_and_K
from worldmesh_gs.checkpoint import resume_trainable_state, save_training_checkpoint
from worldmesh_gs.gaussian_model import init_gaussians_from_ply
from worldmesh_gs.losses import total_loss
from worldmesh_gs.optimizers import build_optimizers
from worldmesh_gs.render import render_rgbd
from worldmesh_gs.utils import load_cameras_json, load_depth_npy, load_image_rgb01, scene_scale_from_points


def build_strategy() -> DefaultStrategy:
    # Disable built-in opacity reset; SPEC requires explicit fill_(-4.0) every 3000 iters.
    return DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=2e-4,
        grow_scale3d=0.01,
        refine_every=100,
        refine_start_iter=500,
        refine_stop_iter=15000,
        reset_every=2**31 - 1,
    )


def run_training_step(
    step: int,
    cam: dict,
    params: torch.nn.ParameterDict,
    optimizers: Dict[str, torch.optim.Optimizer],
    strategy: DefaultStrategy,
    strat_state: dict,
    img_dir: Path,
    depth_dir: Path,
    device: torch.device,
) -> float:
    """One random-camera iteration; returns detached loss scalar."""
    cid = int(cam["id"])
    w, h = int(cam["width"]), int(cam["height"])
    img_path = img_dir / f"{cid:04d}.png"
    dep_path = depth_dir / f"{cid:04d}.npy"
    gt_rgb_np = load_image_rgb01(img_path)
    gt_depth_np = load_depth_npy(dep_path)
    gt_rgb = torch.from_numpy(gt_rgb_np).to(device=device, dtype=torch.float32)
    gt_depth = torch.from_numpy(gt_depth_np).to(device=device, dtype=torch.float32)
    viewmat, K = viewmat_and_K(cam, device=device)
    rgb, depth, meta = render_rgbd(params, viewmat, K, w, h, sh_degree=3, packed=False)
    strategy.step_pre_backward(params, optimizers, strat_state, step, meta)
    loss, parts = total_loss(rgb, depth, gt_rgb, gt_depth)
    loss_scalar = float(loss.detach().cpu())
    loss.backward()
    strategy.step_post_backward(params, optimizers, strat_state, step, meta, packed=False)
    for opt in optimizers.values():
        opt.step()
        opt.zero_grad(set_to_none=True)
    del gt_rgb, gt_depth, rgb, depth, loss, parts, viewmat, K, meta
    if step > 0 and step % 3000 == 0:
        params["opacities"].data.fill_(-4.0)
    return loss_scalar


def train(
    data_dir: Path,
    n_iters: int,
    resume: Path | None = None,
    checkpoint_every: int = 5000,
    seed: int = 0,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Training requires CUDA (RTX 4090 target).")

    cams_path = data_dir / "cameras.json"
    img_dir = data_dir / "images"
    depth_dir = data_dir / "depth_maps"
    ply_path = data_dir / "point_cloud.ply"
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cameras: List[dict] = load_cameras_json(cams_path)
    if not ply_path.is_file():
        raise FileNotFoundError(f"Missing {ply_path}; run wmgs-init-pc first.")

    strategy = build_strategy()
    start = 0
    if resume is not None and resume.is_file():
        params, optimizers, start = resume_trainable_state(resume, device)
    else:
        params = init_gaussians_from_ply(ply_path, device=device)
        optimizers = build_optimizers(params)

    strategy.check_sanity(params, optimizers)

    pts = params["means"].detach().cpu().numpy()
    scene_scale = scene_scale_from_points(pts)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)

    n_cams = len(cameras)

    for step in range(start, n_iters):
        idx = random.randint(0, n_cams - 1)
        cam = cameras[idx]
        loss_scalar = run_training_step(
            step, cam, params, optimizers, strategy, strat_state, img_dir, depth_dir, device
        )

        if (step + 1) % checkpoint_every == 0 or step + 1 == n_iters:
            save_training_checkpoint(ckpt_dir / f"ckpt_{step + 1:06d}.pt", step, params, optimizers)

        if step % 500 == 0:
            print(f"iter {step} n_gaussians={params['means'].shape[0]} loss={loss_scalar:.6f}")

    save_training_checkpoint(ckpt_dir / "ckpt_latest.pt", n_iters - 1, params, optimizers)
    print("Training done.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, default=Path("data"))
    ap.add_argument("--n_iters", type=int, default=30000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--checkpoint_every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(
        data_dir=args.data_dir,
        n_iters=args.n_iters,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

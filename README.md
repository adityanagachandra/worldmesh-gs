# worldmesh-gs

Our attempt at recreating ; Geometry-regularized 3DGS reconstruction — WorldMesh paper (Schneider & Dai, 2026),

currently reconstruction stage only.

---

## Repo Purpose

This repo implements the 3DGS reconstruction described in Section 3.3 of WorldMesh,
specifically the geometry-regularized optimization that uses mesh-rendered depth maps
as a hard geometric prior. It does NOT implement scene generation, diffusion, or mesh
construction — those are assumed done and their outputs provided as inputs.

---

## Key Files

| File | Purpose |
|------|---------|
| AGENT.md | Read first. Coding agent instructions and session protocol. |
| SPEC.md | Immutable mathematical spec. Ground truth for all implementation. |
| IMPLEMENTATION.md | Live state tracker. Updated by agent after each stage. |
| data/README.md | Data format contract. |
| tests/README.md | Explicit pass/fail criteria for every test. |
| src/README.md | Source file layout guide. |

---

## Setup

Use **Python 3.10–3.12** and a **CUDA 12.x** PyTorch build for a prebuilt `gsplat` wheel on an RTX 4090 (avoids JIT-compiling CUDA against an old system `nvcc`). See `requirements-cuda.txt`.

```bash
# 1) PyTorch with GPU (example: CUDA 12.4 wheels)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2) This package + gsplat, kornia, etc.
pip install -e ".[dev]"

# 3) Verify and record versions in IMPLEMENTATION.md
python -c "import gsplat; print('gsplat', gsplat.__version__)"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda)"

# 4) Populate data/ (images/, depth_maps/, cameras.json) — see data/README.md

# 5) Point cloud from mesh-rendered depth
python src/init_pointcloud.py --cameras data/cameras.json \
                               --depth_dir data/depth_maps \
                               --output data/point_cloud.ply

# 6) Train (checkpoints/ckpt_latest.pt) and optional render
python src/train.py --data_dir data/ --n_iters 30000
python src/infer.py --data_dir data/ --checkpoint checkpoints/ckpt_latest.pt --output_dir renders/
```

Console entry points (same as `src/*.py`): `wmgs-init-pc`, `wmgs-train`, `wmgs-infer`.

**Quick synthetic smoke (GPU):** `python scripts/smoke_optimization.py` — writes `data/synthetic/`, builds a PLY, runs a short training loop. See `data/README.md` (Synthetic data).

---

## Method Summary

Standard 3DGS (Kerbl et al. 2023) with two modifications:

**1. Initialization**: Instead of COLMAP sparse point cloud, Gaussians are
initialized from a dense point cloud back-projected from mesh-rendered depth maps.
This gives ~500k–5M points vs. COLMAP's ~10–100k, with geometrically correct
placement before any optimization.

**2. Loss**: Adds a depth regularization term weighted at λ_d = 0.7:

    L = 0.8 * L1(I, Î) + 0.2 * L_DSSIM(I, Î) + 0.7 * ||D_mesh - D_gs||_1

The depth term prevents Gaussian drift in the sparse-view regime (24 views/room),
pinning Gaussian positions to the known mesh geometry throughout optimization.

---

## Reference

WorldMesh: Generating Navigable Multi-Room 3D Scenes via Mesh-Conditioned Image Diffusion
Manuel-Andreas Schneider, Angela Dai — TU Munich, arXiv:2603.22972 (2026)

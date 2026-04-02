# Implementation Specification
# DO NOT MODIFY — This is the ground truth reference for all implementation decisions.
# If something here conflicts with gsplat docs, flag it in IMPLEMENTATION.md and stop.

---

## Pipeline Inputs (Given — Do Not Implement)

- N synthesized images {I_i}: 1376×768 PNG, uint8, RGB
- Camera poses {c_i}: analytically constructed, OpenCV convention
  (Y-down, Z-forward), world-to-camera [R|t]
- FoV: 60° for all cameras → fx = fy = W / (2 * tan(30° * π/180)) ≈ 688.0 for W=1376
- Depth maps {D_i}: float32 .npy, metric depth in meters,
  rendered from scaffold mesh — treated as ground truth geometry
- All data lives under data/ — see data/README.md for full schema

---

## Stage 1: Point Cloud Initialization

Back-project all depth maps to world space to produce a dense point cloud.

For each camera c_i, for each pixel (u, v) with mesh-rendered depth d = D_i(u,v):

    xc = (u - cx) * d / fx
    yc = (v - cy) * d / fy
    zc = d
    p_world = R_wc @ [xc, yc, zc]^T + t_wc

Where the cam-to-world transform is derived by inverting the world-to-cam [R|t]:
    R_wc = R^T
    t_wc = -R^T @ t

Valid depth mask: only back-project pixels where D_i(u,v) > 0.01 (skip zero/invalid).

Merge all per-camera point clouds, then voxel downsample at voxel_size=0.01m.

Output: data/point_cloud.ply (overwrite if exists)

---

## Stage 2: Gaussian Parameter Initialization

Load data/point_cloud.ply. Initialize one Gaussian per point.

Parameter shapes and initialization values:

    means:     (N, 3)   float32  — from PLY vertex positions
    scales:    (N, 3)   float32  — log-parameterized, all initialized to -4.0
                                   (exp(-4) ≈ 0.018m effective scale)
    quats:     (N, 4)   float32  — [w, x, y, z] convention
                                   initialized to [1, 0, 0, 0] (identity rotation)
    opacities: (N,)     float32  — logit-parameterized, initialized to 0.0
                                   (sigmoid(0.0) = 0.5)
    sh:        (N, 16, 3) float32 — SH degree=3 → (3+1)^2 = 16 coefficients
                                    DC component (sh[:,0,:]) = 0.5, rest = 0.0

All parameters require_grad=True.

---

## Stage 3: Loss Function

    L = (1 - λ_s) * L1(I_i, Î_i)
      + λ_s       * L_DSSIM(I_i, Î_i)
      + λ_d       * || D_i - D^S_i ||_1 (masked)

Constants:
    λ_s = 0.2
    λ_d = 0.7

Definitions:
    L1        = mean absolute error, pixel-wise, over full image
    L_DSSIM   = 1 - SSIM(I_i, Î_i)    [use kornia.losses.ssim_loss, window_size=11]
    D^S_i     = depth rendered from current Gaussian scene at camera c_i
    D_i       = mesh depth map (fixed ground truth)

Depth loss masking:
    Only supervise pixels where D_i > 0.01
    mask = D_i > 0.01
    depth_loss = λ_d * mean(|D_i[mask] - D^S_i[mask]|)

The depth loss must be computed every iteration. Do not conditionally skip it.

---

## Stage 4: Optimizer

Adam optimizer with separate parameter groups:

    means:      lr = 1.6e-4
    scales:     lr = 5e-3
    quats:      lr = 1e-3
    opacities:  lr = 5e-2
    sh:         lr = 2.5e-3

No learning rate scheduler unless explicitly added later. Do not add one speculatively.

---

## Stage 5: Density Control

Use gsplat's DefaultStrategy. Do not implement custom densification.

    from gsplat import DefaultStrategy

    strategy = DefaultStrategy(
        prune_opa       = 0.005,
        grow_grad2d     = 2e-4,
        grow_scale3d    = 0.01,
        refine_every    = 100,
        refine_start_iter = 500,
        refine_stop_iter  = 15000,
    )

Opacity reset schedule:
    Every 3000 iterations (and iteration > 0), reset all opacities:
        params['opacities'].data.fill_(-4.0)
    This is separate from DefaultStrategy — implement it explicitly in the training loop.

---

## Stage 6: Forward Pass Constraints (Apply Every Iteration)

Quaternion normalization — apply before every rasterization call:
    quats_norm = F.normalize(params['quats'], dim=-1)

Scale clamping — apply before every rasterization call:
    scales_clamped = torch.clamp(params['scales'], min=-10.0, max=2.0)
    scales_exp = torch.exp(scales_clamped)
    Effective range: [exp(-10), exp(2)] = [4.5e-5m, 7.4m]

Pass quats_norm and scales_exp (not the raw parameters) into the rasterizer.

---

## Stage 7: Render Mode

gsplat rasterization must be called with render_mode="RGB+D" to get depth output.
The return tensor renders has shape (1, H, W, 4):
    pred_img   = renders[0, :, :, :3]   — RGB
    pred_depth = renders[0, :, :,  3]   — depth

---

## Training Hyperparameters

    n_iters        = 30000
    sh_degree      = 3
    random camera  sampling per iteration (uniform over all cameras)
    images/depths  loaded to GPU per-iteration, not preloaded

---

## Known Failure Modes — Agent Must Guard Against These

1. Quaternion drift: always normalize before rasterization (see Stage 6)
2. Depth zero supervision: always apply depth mask (see Stage 3)
3. Camera convention mismatch: inputs are OpenCV (Y-down, Z-forward).
   If rendered images appear upside-down during test_render_quality, apply:
       w2c[:3, 1:3] *= -1
   and log this in IMPLEMENTATION.md under Decisions Made.
4. Optimizer state corruption during densification: use DefaultStrategy,
   do not implement custom densification logic.
5. VRAM overflow: images and depths must be moved to GPU per-iteration,
   not preloaded. Assert that no image tensor lives on GPU outside the
   training loop body.

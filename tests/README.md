# Test Definitions
# Each test has explicit PASS criteria. The agent must run the test and
# confirm all criteria are met before marking a stage DONE.

---

## test_backprojection.py  (Stage 1)

Tests that the PLY initialization produces a valid, geometrically correct point cloud.

PASS criteria:
- data/point_cloud.ply exists
- Point count > 100,000
- No NaN or Inf values in any point coordinate
- Point cloud bounding box matches expected room dimensions:
    x_range, y_range in [1m, 50m]   (plausible indoor scene)
    z_range (height) in [1m, 5m]     (floor to ceiling)
- Running twice produces identical output (deterministic)

FAIL indicators:
- PLY is empty or <10k points (depth mask bug or invalid depth files)
- Points cluster at origin (camera convention inversion error)
- NaN values (division by zero in back-projection — fx/fy likely zero)

---

## test_gaussian_init.py  (Stage 2)

Tests that Gaussian parameters are correctly initialized from the PLY.

PASS criteria:
- params['means'].shape    == (N, 3)
- params['scales'].shape   == (N, 3)
- params['quats'].shape    == (N, 4)
- params['opacities'].shape == (N,)
- params['sh'].shape       == (N, 16, 3)
- N matches PLY vertex count exactly
- All parameters require_grad == True
- sigmoid(opacities).min() > 0.45 and sigmoid(opacities).max() < 0.55
  (all initialized near 0.5)
- ||quats||_2 ≈ 1.0 for all rows (unit norm, tolerance 1e-5)
- sh[:, 0, :].mean() ≈ 0.5 (DC component correctly set)
- sh[:, 1:, :].abs().max() < 1e-6 (non-DC terms are zero)

FAIL indicators:
- Shape mismatch (wrong SH coefficient count — recheck (degree+1)^2)
- Opacities not near 0.5 (wrong initialization value)
- Quaternions not unit norm (missing initialization normalization)

---

## test_depth_loss.py  (Stage 3)

Tests loss function correctness in isolation using a synthetic known-geometry scene.

Setup:
- Create a single flat plane at z=2.0m, viewed from a camera at z=0
- Render a trivial depth map D_gt: all pixels = 2.0 except border = 0.0 (invalid)
- Initialize 1000 Gaussians on the plane with small random offsets
- Run 100 gradient steps

PASS criteria:
- Depth loss starts > 0.05 and decreases monotonically over 100 steps
- After 100 steps: mean(|D_rendered - D_gt|)[valid_mask] < 0.05m
- Photometric loss is also decreasing (not increasing due to depth loss fighting it)
- No NaN in loss at any step
- Gradient flows to params['means'] (means.grad is not None and not all-zero)

FAIL indicators:
- Depth loss = 0.0 immediately (mask applied incorrectly, all pixels masked out)
- Depth loss not decreasing (λ_d too high, or depth gradient not flowing)
- NaN loss (scale explosion — check clamping is applied)

---

## test_training_stability.py  (Stages 4, 5, 6)

Tests that a full training run is numerically stable and densification works.

Setup:
- Use actual data from data/ (or a 1-room subset if available)
- Run for 1500 iterations

PASS criteria:
- All 1500 iterations complete without NaN or Inf loss
- Loss is generally decreasing over the run (allow some noise)
- Gaussian count at iter 500: N_0 (initial from PLY)
- Gaussian count at iter 1000: > N_0 * 1.1  (densification fired)
- Gaussian count at iter 1500: < 2,000,000  (no runaway growth)
- Peak VRAM usage < 20GB
- No image tensors remain on GPU between iterations
  (check with torch.cuda.memory_allocated() before and after data loading)

FAIL indicators:
- NaN at first iteration (quaternion not normalized before rasterization)
- Gaussian count never increases (DefaultStrategy not connected to optimizer)
- Gaussian count explodes to >5M (grow thresholds too aggressive)
- VRAM OOM (images preloaded to GPU — check loading convention)

---

## test_render_quality.py  (Stage 7 — End-to-End)

Tests final reconstruction quality after full 30k iteration training run.

Setup:
- Train on all cameras in data/
- Render from every training camera at iter 30000
- Compare against ground truth images {I_i}

PASS criteria:
- Mean PSNR across all training views > 22 dB
- No individual view has PSNR < 15 dB (no catastrophically broken views)
- Rendered depth maps visually match mesh depth maps
  (qualitative check — save side-by-side comparison images to tests/output/)
- Final Gaussian count in [100k, 2M]

Note on the PSNR bar:
22 dB is intentionally loose. This is a fitting task (training views = eval views),
not novel view synthesis. If PSNR < 22 dB after 30k iters on training views,
something is structurally wrong — likely the depth loss overwhelming photometric
signal (check λ_d) or a camera convention error.

FAIL indicators:
- PSNR < 18 dB: likely camera convention error or depth mask bug
- PSNR 18-22 dB: likely λ_d too high, depth loss dominating appearance
- Rendered images all gray/black: SH not being evaluated, check sh_degree param
- Rendered images correct but blurry: insufficient densification, lower grow thresholds

---

## Running All Tests

```bash
pytest tests/ -v

# Individual stages
python tests/test_backprojection.py
python tests/test_gaussian_init.py
python tests/test_synthetic_smoke.py   # synthetic folder + PLY, CPU only
python tests/test_depth_loss.py
python tests/test_training_stability.py

# End-to-end (only after all above pass)
python tests/test_render_quality.py
```

GPU smoke (synthetic data + short train): `python scripts/smoke_optimization.py` from repo root.

All tests should be runnable from the repo root with no arguments.
Tests that require data/ to be populated will skip gracefully if data is absent.

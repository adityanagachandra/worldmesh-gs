# Source Directory

Agent writes all implementation files here. Suggested structure:

```
src/
├── init_pointcloud.py     # CLI → worldmesh_gs.init_pointcloud
├── train.py               # CLI → worldmesh_gs.train
├── infer.py               # CLI → worldmesh_gs.infer
└── worldmesh_gs/
    ├── init_pointcloud.py # Stage 1: depth back-projection → PLY
    ├── gaussian_model.py  # Stage 2: Gaussian tensors from PLY
    ├── losses.py          # Stage 3: L1 + DSSIM + depth
    ├── render.py          # gsplat RGB+D wrapper
    ├── optimizers.py      # Stage 4: per-parameter Adam (edit here for optimizer experiments)
    ├── train.py           # Stages 4–6: DefaultStrategy, loop, checkpoints
    ├── infer.py           # Load ckpt → render all views
    ├── checkpoint.py      # Save/load; resume with any N
    ├── cameras.py         # viewmat + K tensors
    └── utils.py           # I/O, voxel downsample, scene scale
```

## File Ownership

- init_pointcloud.py: standalone script, callable directly
  Usage: python src/init_pointcloud.py --cameras data/cameras.json
                                        --depth_dir data/depth_maps
                                        --output data/point_cloud.ply

- train.py: main entry point
  Usage: python src/train.py --data_dir data/ --n_iters 30000

## Imports

All files import from each other using relative imports within src/.
Tests in tests/ import from src/ using sys.path manipulation or the package
being installed in editable mode (pip install -e .).

## What Not to Put Here

- No data files
- No checkpoint files (save to checkpoints/ which the agent should create)
- No test code (tests live in tests/)

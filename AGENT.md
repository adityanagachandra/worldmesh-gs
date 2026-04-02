# WorldMesh Geometry-Regularized 3DGS — Agent Context

## Your Task
Implement geometry-regularized 3DGS reconstruction as described in SPEC.md.
This is the reconstruction stage only — images, cameras, and depth maps are
already provided. You are NOT implementing scene generation, diffusion, or
mesh construction.

## Codebase
- Backend: gsplat (https://docs.gsplat.studio)
- ALWAYS check gsplat docs via web search before writing any gsplat API calls.
  Do not rely on training knowledge for gsplat — the API changes frequently.
- Python 3.10+, PyTorch 2.x, CUDA 12.x

## Constraints
- Single GPU target: RTX 4090 (24GB VRAM)
- No COLMAP, no SfM — cameras are analytically known
- Depth supervision is mandatory — do not simplify it away
- Do not add features not in SPEC.md without flagging them in IMPLEMENTATION.md

## Working Definition
A stage is "done" when its corresponding test in tests/ passes without error.
Update IMPLEMENTATION.md after completing each stage.
Stop and wait for confirmation before moving to the next stage.

## On Ambiguity
If you encounter anything not covered by SPEC.md or this document, do NOT guess.
Append a note under ## Blockers in IMPLEMENTATION.md and stop.

## Session Protocol
1. Read AGENT.md → SPEC.md → IMPLEMENTATION.md in that order before writing any code
2. Implement only the stage specified in the session prompt
3. Run the corresponding test from tests/
4. Update IMPLEMENTATION.md with status + any decisions made
5. Stop and report back

## Environment (Fill In Before First Session)
gsplat==FILL_IN        # run: python -c "import gsplat; print(gsplat.__version__)"
torch==FILL_IN         # run: python -c "import torch; print(torch.__version__)"
cuda==FILL_IN          # run: python -c "import torch; print(torch.version.cuda)"

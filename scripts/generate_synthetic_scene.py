#!/usr/bin/env python3
"""Generate synthetic cameras.json + images + depths (for smoke tests)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from worldmesh_gs.synthetic_scene import write_synthetic_room


def main() -> None:
    p = argparse.ArgumentParser(description="Write synthetic multi-view data under OUTPUT/")
    p.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=_REPO / "data" / "synthetic",
        help="Directory (default: data/synthetic)",
    )
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--n-cams", type=int, default=4)
    args = p.parse_args()
    write_synthetic_room(args.output, width=args.width, height=args.height, n_cams=args.n_cams)
    print(f"Wrote {args.n_cams} views to {args.output.resolve()}")


if __name__ == "__main__":
    main()

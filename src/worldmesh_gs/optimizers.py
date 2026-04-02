"""Adam parameter groups (SPEC Stage 4)."""

from __future__ import annotations

from typing import Dict

import torch


def build_optimizers(params: torch.nn.ParameterDict) -> Dict[str, torch.optim.Optimizer]:
    return {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2),
        "sh": torch.optim.Adam([params["sh"]], lr=2.5e-3),
    }

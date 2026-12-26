"""Protocol constants and config loading of exp-59: LDAM-DRW on the frozen readout.

The merged config is exp-49's (features, allocations, training recipe) with this study's outputs
and its own protocol under ``ldam``; exp-49's output root is kept as ``intended_outputs``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import copy
from pathlib import Path
from typing import Any

from imbalance_benchmark.common import REPO_ROOT, load_config

from intended import load_protocol_config, validate_protocol

__all__ = [
    "CONTROL",
    "METHOD",
    "PROTOCOL",
    "SCREEN_DRAWS",
    "REPORT_DIR",
    "SCALE",
    "load_study_config",
]

METHOD = "ldam_drw"
CONTROL = "cosine_ce"
SCALE = 30.0
PROTOCOL = {
    "id": "ldam-drw-readout-v2",
    "scale": SCALE,
    "max_m": [0.0, 0.05, 0.1, 0.3, 0.5, 0.7, 1.0],
    "lr": [3e-5, 1e-4, 3e-4, 0.001, 0.003, 0.01, 0.03],
    "screen": {
        "starts": [0.4, 0.6, 0.8],
        "described_starts": [0.0, 1.0],
        "tolerance_pp": 0.25,
        "budget_factor": 4,
        "budget_gain_pp": 1.0,
        "budget_splits": 2,
    },
}
SCREEN_DRAWS = {"bracs": [0, 1, 2], "tcga_ut": [0]}
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Own YAML over exp-49's validated merged config; any protocol deviation is rejected."""
    own = load_config(path)
    config = copy.deepcopy(load_protocol_config(REPO_ROOT / own["intended_config"]))
    validate_protocol(config)
    draws = SCREEN_DRAWS[config["dataset"]["name"]]
    expected = {**PROTOCOL, "screen": {**PROTOCOL["screen"], "draws": draws}}
    if own["protocol"] != expected:
        raise ValueError(f"protocol differs from {expected}: {own['protocol']}")
    config["ldam"] = own["protocol"]
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": own["paths"]["outputs"]}
    return config

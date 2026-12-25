"""Protocol constants, config loading and paths of exp-57: OKO set learning on the frozen readout.

The merged config is exp-49's (features, allocations, solver) with this study's outputs and its
own protocol under ``oko``; exp-49's output root is kept as ``intended_outputs``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import copy
from pathlib import Path
from typing import Any

from imbalance_benchmark.common import REPO_ROOT, load_config

from intended import load_protocol_config, validate_protocol

__all__ = [
    "METHOD",
    "ODD_COUNTS",
    "REPORT_DIR",
    "SCREENS",
    "intended_config",
    "load_study_config",
]

METHOD = "oko"
ODD_COUNTS = {"bracs": (1, 2, 4, 6), "tcga_ut": (1, 2, 4, 8)}
SCREENS = {
    "bracs": {"draws": [0, 1, 2], "multipliers": [1, 2, 4, 8], "tolerance_pp": 0.25},
    "tcga_ut": {"draws": [0], "multipliers": [1, 2, 4], "tolerance_pp": 0.25},
}
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Own YAML over exp-49's validated merged config; any protocol deviation is rejected."""
    own = load_config(path)
    config = copy.deepcopy(load_protocol_config(REPO_ROOT / own["intended_config"]))
    validate_protocol(config)
    dataset = config["dataset"]["name"]
    expected = {
        "id": "oko-readout-v1",
        "odd_counts": list(ODD_COUNTS[dataset]),
        "screen": SCREENS[dataset],
    }
    if own["protocol"] != expected:
        raise ValueError(f"protocol differs from {expected}: {own['protocol']}")
    config["oko"] = own["protocol"]
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": own["paths"]["outputs"]}
    return config


def intended_config(config: dict[str, Any]) -> dict[str, Any]:
    """The merged config pointing at exp-49's outputs."""
    return {**config, "paths": {"outputs": config["intended_outputs"]}}

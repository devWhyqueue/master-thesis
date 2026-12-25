"""Protocol constants and config loading of exp-58: SMOTE on the frozen readout.

The merged config is exp-49's (features, allocations, solver) with this study's outputs and its
own protocol under ``smote``; exp-49's output root is kept as ``intended_outputs``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import copy
from pathlib import Path
from typing import Any

from imbalance_benchmark.common import REPO_ROOT, load_config

from intended import load_protocol_config, validate_protocol

__all__ = ["ARM", "METHOD", "NEIGHBOURS", "REPORT_DIR", "load_study_config"]

METHOD = "smote"
ARM = "r100"
NEIGHBOURS = (1, 3, 5, 10)
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Own YAML over exp-49's validated merged config; any protocol deviation is rejected."""
    own = load_config(path)
    config = copy.deepcopy(load_protocol_config(REPO_ROOT / own["intended_config"]))
    validate_protocol(config)
    expected = {"id": "smote-readout-v1", "neighbours": list(NEIGHBOURS)}
    if own["protocol"] != expected:
        raise ValueError(f"protocol differs from {expected}: {own['protocol']}")
    config["smote"] = own["protocol"]
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": own["paths"]["outputs"]}
    return config

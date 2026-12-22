"""Protocol constants, config loading and paths of exp-56: the revised DisAlign on BRACS and TCGA-UT.

The merged config is exp-49's (frozen CE heads, allocations, stage-two recipe) with this study's
outputs and its fixed learning rate; exp-49's output root is kept as ``intended_outputs``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import copy
from pathlib import Path
from typing import Any, NamedTuple

from imbalance_benchmark.common import REPO_ROOT, load_config

from analyze.paths import run_dir

from intended import load_protocol_config, lr_paths, validate_protocol

__all__ = [
    "BALANCED_GAMMA",
    "DIAGNOSTICS",
    "EXP49_ANALYSIS",
    "GRIDS",
    "METHOD",
    "PROTOCOL",
    "REPORT_DIR",
    "SAME_BA_PP",
    "Fit",
    "fit_dir",
    "intended_config",
    "load_study_config",
    "record_dir",
]

GRIDS = {"ablation": (0.5, 1.0, 1.5, 2.0), "revised": (1.5, 2.0, 3.0, 4.0)}
BALANCED_GAMMA = 1.0
PROTOCOL = {
    "id": "disalign-revision-v1",
    "learning_rate": 0.01,
    "balanced_gamma": BALANCED_GAMMA,
    "grids": {name: list(grid) for name, grid in GRIDS.items()},
}
METHOD = "disalign"
SAME_BA_PP = 1e-8
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"
_EXP49 = (
    REPO_ROOT / "experiments/03_class_imbalance/02_mitigation/49_intended_mitigation"
)
DIAGNOSTICS = _EXP49 / "diagnostics/disalign"
EXP49_ANALYSIS = _EXP49 / "report/analysis.json"


class Fit(NamedTuple):
    """One unique calibrator: where in the design, at which class ratio and strength."""

    split: int
    draw: int
    arm: str
    gamma: float


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Own YAML over exp-49's validated merged config, with the revised learning rate."""
    own = load_config(path)
    if own["protocol"] != PROTOCOL:
        raise ValueError(f"protocol differs from {PROTOCOL}: {own['protocol']}")
    config = copy.deepcopy(load_protocol_config(REPO_ROOT / own["intended_config"]))
    validate_protocol(config)
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": own["paths"]["outputs"]}
    config["mitigation"]["train"]["stage2"]["lr"] = PROTOCOL["learning_rate"]
    return config


def intended_config(config: dict[str, Any]) -> dict[str, Any]:
    """The merged config pointing at exp-49's outputs."""
    return {**config, "paths": {"outputs": config["intended_outputs"]}}


def record_dir(config: dict[str, Any], fit: Fit) -> Path:
    """exp-49-shaped run-record directory of one calibrator."""
    paths = lr_paths(config)[fit.split]
    return run_dir(paths, fit.arm, METHOD, fit.gamma, fit.draw)


def fit_dir(config: dict[str, Any], fit: Fit) -> Path:
    """Cached calibrator and audit, kept apart from the run records with test scores."""
    paths = lr_paths(config)[fit.split]
    cache = {"results": paths["root"] / "calibrators"}
    return run_dir(cache, fit.arm, METHOD, fit.gamma, fit.draw)

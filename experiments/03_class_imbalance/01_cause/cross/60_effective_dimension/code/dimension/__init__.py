"""Config loading and paths of exp-60: why the readout works although d is large."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from imbalance_benchmark.common import REPO_ROOT, load_config, output_root

from centre import N_DRAWS, N_SPLITS

__all__ = [
    "KEYS",
    "PROTOCOL_ID",
    "REPORT_DIR",
    "load_study_config",
    "spectrum_path",
    "unit_path",
]

KEYS = [(split, draw) for split in range(N_SPLITS) for draw in range(N_DRAWS)]
PROTOCOL_ID = "effective-dimension-v1"
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Exp-25/26's config with this study's outputs and protocol."""
    own = load_config(path)
    if own["protocol"]["id"] != PROTOCOL_ID:
        raise ValueError(f"protocol id differs from {PROTOCOL_ID}: {own['protocol']}")
    damage = load_config(REPO_ROOT / own["damage_config"])
    return {
        **damage,
        "paths": own["paths"],
        "protocol": own["protocol"],
        "source_outputs": {"damage": damage["paths"]["outputs"]},
    }


def unit_path(config: dict[str, Any], unit: str, split: int, draw: int) -> Path:
    """Stored lambda path of one unit: ``P<patients>``, ``k<components>`` or ``r100``."""
    return output_root(config) / f"split={split}" / unit / f"draw_{draw}.npz"


def spectrum_path(config: dict[str, Any], split: int, draw: int) -> Path:
    """Stored covariance spectrum of one balanced training set."""
    return unit_path(config, "spectrum", split, draw)

"""Validation-only strength selection from the stored exp-49 diagnostics, and its lock.

Every candidate score comes from ``diagnostics/disalign``; no test score is read. The lock is
written once. Later stages recompute it and refuse to run if anything it depends on changed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imbalance_benchmark.common import write_json

from analyze.paths import shard_keys

from disalign_revision import (
    BALANCED_GAMMA,
    DIAGNOSTICS,
    GRIDS,
    PROTOCOL,
    REPORT_DIR,
    SAME_BA_PP,
    Fit,
)

__all__ = [
    "choose",
    "diagnostic_scores",
    "load_lock",
    "lock_path",
    "lock_selection",
    "planned_fits",
    "protocol_digest",
    "references",
    "selected_gamma",
]

_FILES = ("validation.csv", "gamma.csv")
_KEYS = ["split", "draw"]
_REPLAYED = 2.0


def _read(name: str, dataset: str, directory: Path) -> pd.DataFrame:
    frame = pd.read_csv(directory / name)
    return frame.query("dataset == @dataset")


def _pivot(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return frame.pivot(index=_KEYS, columns="gamma", values=column)


def diagnostic_scores(dataset: str, directory: Path = DIAGNOSTICS) -> pd.DataFrame:
    """Validation BA (%) at learning rate 0.01 per (split, draw) and strength, checked for coverage."""
    base, extension = (_pivot(_read(n, dataset, directory), "adam") for n in _FILES)
    scores = base.join(extension.drop(columns=_REPLAYED))
    scores = scores.filter(sorted(set().union(*GRIDS.values())))
    if list(scores.index) != shard_keys() or not np.isfinite(scores.to_numpy()).all():
        raise ValueError(f"incomplete diagnostic scores for {dataset}")
    if not extension.index.equals(base.index) or not np.allclose(
        extension[_REPLAYED], base[_REPLAYED], rtol=0, atol=SAME_BA_PP
    ):
        raise ValueError(f"diagnostic replays differ for {dataset}")
    return scores


def references(dataset: str, directory: Path = DIAGNOSTICS) -> pd.DataFrame:
    """Per (split, draw): CE penalty and validation BA (%) of CE, BS and each original candidate."""
    frame = _read("validation.csv", dataset, directory)
    shared = frame.groupby(_KEYS)[["penalty", "ce", "bs"]]
    if (shared.nunique() != 1).any(axis=None):
        raise ValueError(f"reference scores differ within one draw of {dataset}")
    return shared.first().join(_pivot(frame, "original"))


def choose(scores: dict[float, float]) -> float:
    """Best validation BA; ties go to the smaller strength."""
    return max(scores, key=lambda gamma: (round(scores[gamma], 10), -gamma))


def protocol_digest(config: dict[str, Any], directory: Path = DIAGNOSTICS) -> str:
    """SHA-256 over protocol, dataset, training recipe and diagnostic files (newline-normalized)."""
    payload = {
        "protocol": PROTOCOL,
        "dataset": config["dataset"]["name"],
        "recipe": config["mitigation"]["train"]["stage2"],
        "exp2_outputs": config["slurm"]["exp2_outputs"],
        "diagnostics": [
            (directory / name).read_text(encoding="utf-8") for name in _FILES
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _selection(config: dict[str, Any], directory: Path) -> dict[str, Any]:
    dataset = config["dataset"]["name"]
    scores = diagnostic_scores(dataset, directory)
    selection: dict[str, Any] = {name: {} for name in GRIDS}
    for name, grid in GRIDS.items():
        for split, draw in shard_keys():
            row = {gamma: float(scores.at[(split, draw), gamma]) for gamma in grid}
            gamma = choose(row)
            chosen = {"gamma": gamma, "validation_ba": row[gamma]}
            selection[name][f"{split}-{draw}"] = chosen
    return {
        "dataset": dataset,
        "rule": "max validation patient-macro BA; ties: smaller gamma",
        "protocol": PROTOCOL,
        "fingerprint": protocol_digest(config, directory),
        "selection": selection,
    }


def lock_path(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """The dataset's selection lock file."""
    return report_dir / f"selection_{config['dataset']['name']}.json"


def lock_selection(
    config: dict[str, Any],
    report_dir: Path = REPORT_DIR,
    directory: Path = DIAGNOSTICS,
) -> Path:
    """Write the lock once; an existing lock must equal the recomputed one."""
    path = lock_path(config, report_dir)
    if path.is_file():
        load_lock(config, report_dir, directory)
    else:
        write_json(path, _selection(config, directory))
    return path


def load_lock(
    config: dict[str, Any],
    report_dir: Path = REPORT_DIR,
    directory: Path = DIAGNOSTICS,
) -> dict[str, Any]:
    """The locked selection; refused if missing or stale."""
    path = lock_path(config, report_dir)
    if not path.is_file():
        raise ValueError(f"no selection lock at {path}")
    locked = json.loads(path.read_text(encoding="utf-8"))
    if locked != _selection(config, directory):
        raise ValueError(f"stale selection lock {path}")
    return locked


def selected_gamma(lock: dict[str, Any], grid: str, shard: tuple[int, int]) -> float:
    """Locked strength of one grid and (split, draw)."""
    return float(lock["selection"][grid][f"{shard[0]}-{shard[1]}"]["gamma"])


def planned_fits(lock: dict[str, Any]) -> dict[Fit, float | None]:
    """Every unique calibrator with its diagnostic validation BA (``None`` at balanced ratio)."""
    fits: dict[Fit, float | None] = {}
    for split, draw in shard_keys():
        fits[Fit(split, draw, "r1", BALANCED_GAMMA)] = None
        for grid in GRIDS:
            chosen = lock["selection"][grid][f"{split}-{draw}"]
            fits[Fit(split, draw, "r100", chosen["gamma"])] = chosen["validation_ba"]
    return fits

"""Validation-only recipe/checkpoint selection per split, its lock, and the advancement gate.

Selection reads only validation patient-macro BA of the balanced MLR readout of each screening
checkpoint (draw 0, r100). Among candidates within ``EARLY_TOLERANCE_PP`` of the best, the
earliest checkpoint wins; if both recipes qualify at that checkpoint, ``TIE_ORDER`` (B first)
decides. The lock is written once and never changed; a recomputation that disagrees raises.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import write_json

from intended.fit_lr import LAMBDA_NAME

from efficient_lora import (
    CHECKPOINTS,
    EARLY_TOLERANCE_PP,
    GATE_DRAWS,
    GATE_MIN_GAIN_PP,
    GATE_MIN_SPLITS,
    RECIPES,
    SCREEN_ARM,
    SCREEN_DRAW,
    TIE_ORDER,
    frozen_dir,
    record_dir,
    run_root,
    study_file,
)

__all__ = [
    "GATE_NAME",
    "SELECTION_NAME",
    "choose",
    "gate_decision",
    "load_lock",
    "lock_selection",
    "run_gate",
    "selected_val_ba",
    "summary_path",
]

SELECTION_NAME = "selection.json"
GATE_NAME = "gate.json"
_SPLITS = (0, 1, 2)


def choose(scores: dict[tuple[str, int], float]) -> tuple[str, int]:
    """(recipe, step) by the protocol rule from validation BA (pp) of every candidate."""
    best = max(scores.values())
    near = [
        key
        for key, value in scores.items()
        if value >= best - EARLY_TOLERANCE_PP - 1e-9
    ]
    step = min(s for _, s in near)
    return next((r, step) for r in TIE_ORDER if (r, step) in near)


def summary_path(root: Path, step: int) -> Path:
    """The MLR summary JSON of one checkpoint of one run."""
    return root / f"mlr_{step}.json"


def selected_val_ba(directory: Path) -> float:
    """Validation BA (pp) at the selected lambda of a run record or MLR summary directory file."""
    path = directory if directory.suffix == ".json" else directory / LAMBDA_NAME
    stored = json.loads(path.read_text(encoding="utf-8"))
    return 100.0 * float(stored["val_scores"][stored["selected_index"]])


def _screen_scores(config: dict[str, Any], split: int) -> dict[tuple[str, int], float]:
    return {
        (r, s): selected_val_ba(
            summary_path(run_root(config, split, SCREEN_ARM, r, SCREEN_DRAW), s)
        )
        for r in RECIPES
        for s in CHECKPOINTS
    }


def _diagnostics(config: dict[str, Any], split: int, draw: int) -> dict[str, float]:
    return {
        "original_lora_mlr": selected_val_ba(
            record_dir(config, split, SCREEN_ARM, "ref", draw)
        ),
        "pretrained_mlr": selected_val_ba(
            frozen_dir(config, split, SCREEN_ARM, "bs", 1.0, draw)
        ),
    }


def load_lock(config: dict[str, Any]) -> dict[int, tuple[str, int]] | None:
    """Locked (recipe, step) per split, or ``None`` before selection."""
    path = study_file(config, SELECTION_NAME)
    if not path.is_file():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(s): (v["recipe"], int(v["step"])) for s, v in stored["selected"].items()
    }


def lock_selection(config: dict[str, Any]) -> Path:
    """Select per split from draw-0 validation scores and write the lock (idempotent)."""
    payload: dict[str, Any] = {"selected": {}, "scores": {}, "diagnostic": {}}
    for split in _SPLITS:
        scores = _screen_scores(config, split)
        recipe, step = choose(scores)
        payload["selected"][str(split)] = {"recipe": recipe, "step": step}
        payload["scores"][str(split)] = {f"{r}{s}": v for (r, s), v in scores.items()}
        payload["diagnostic"][str(split)] = _diagnostics(config, split, SCREEN_DRAW)
    path = study_file(config, SELECTION_NAME)
    if (
        path.is_file()
        and json.loads(path.read_text(encoding="utf-8"))["selected"]
        != payload["selected"]
    ):
        raise ValueError(f"selection differs from the existing lock at {path}")
    write_json(path, payload)
    return path


def gate_decision(
    new: dict[tuple[int, int], float], ref: dict[tuple[int, int], float]
) -> dict[str, Any]:
    """Mean validation gain >= 1 pp over the six draws and a positive split mean in >= 2 of 3 splits."""
    diffs = {key: new[key] - ref[key] for key in ref}
    by_split = {
        s: float(np.mean([v for (k, _), v in diffs.items() if k == s])) for s in _SPLITS
    }
    mean_gain = float(np.mean(list(diffs.values())))
    positive = sum(v > 0 for v in by_split.values())
    return {
        "draws": {
            f"{s}_{d}": {"new": new[(s, d)], "ref": ref[(s, d)], "gain": v}
            for (s, d), v in diffs.items()
        },
        "split_gain": {str(s): v for s, v in by_split.items()},
        "mean_gain": mean_gain,
        "positive_splits": positive,
        "passed": bool(mean_gain >= GATE_MIN_GAIN_PP and positive >= GATE_MIN_SPLITS),
    }


def run_gate(config: dict[str, Any]) -> Path:
    """Gate on draws 1-2 at r100 with each split's locked recipe; writes ``gate.json``."""
    lock = load_lock(config)
    if lock is None:
        raise ValueError("no selection lock; run select first")
    keys = [(s, d) for s in _SPLITS for d in GATE_DRAWS]
    new = {
        (s, d): selected_val_ba(
            summary_path(run_root(config, s, SCREEN_ARM, lock[s][0], d), lock[s][1])
        )
        for s, d in keys
    }
    ref = {
        (s, d): selected_val_ba(record_dir(config, s, SCREEN_ARM, "ref", d))
        for s, d in keys
    }
    payload = {
        **gate_decision(new, ref),
        "lock": {str(s): list(v) for s, v in lock.items()},
        "diagnostic": {f"{s}_{d}": _diagnostics(config, s, d) for s, d in keys},
    }
    path = study_file(config, GATE_NAME)
    write_json(path, payload)
    return path

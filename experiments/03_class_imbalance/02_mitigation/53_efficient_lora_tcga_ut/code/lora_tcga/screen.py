"""Run lists, the step-0 candidate and its refit check, the selection lock with the stop rule, and the CPU sweep.

Candidates per split (draw 0, rho = 100): the pretrained representation (step 0, read out by exp-49's
frozen BS at s = 1) and recipe A at 150, 600 and 1,200 steps. exp-52's ``choose`` takes the earliest
candidate within 0.25 pp of the best, so step 0 wins ties. The lock keeps exp-52's file format, so
exp-52's ``run_task`` extracts test embeddings only at a locked adapted step, and ``load_lock`` reads it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import write_json

from centre import N_DRAWS

from intended.fit_lr import LAMBDA_NAME

from efficient_lora import checkpoint_file, frozen_dir, run_root, study_file
from efficient_lora.readout.mlr import cache_arm, fit_readout, load_split, record_done
from efficient_lora.readout.reference import BA_TOLERANCE_PP
from efficient_lora.readout.sweep import (
    _finished_runs,
    _fit_checkpoint,
    _write_candidate,
)
from efficient_lora.selection import (
    SELECTION_NAME,
    choose,
    load_lock,
    selected_val_ba,
    summary_path,
)
from efficient_lora.training.recipe import RunSpec

from lora_tcga import (
    ARM,
    CHECKPOINTS,
    MAX_STEPS,
    RECIPE,
    SCREEN_DRAW,
    SPLITS,
    STEP0,
    STOP_MIN_GAIN_PP,
    STOP_MIN_SPLITS,
)

__all__ = [
    "PHASES",
    "check_step0",
    "compare_step0",
    "confirm_tasks",
    "lock_selection",
    "phase_tasks",
    "read_json",
    "screen_tasks",
    "step0_check_file",
    "stop_decision",
    "sweep_split",
]

PHASES = ("screen", "confirm")


def read_json(path: Path) -> dict[str, Any]:
    """Parse one JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def screen_tasks() -> list[RunSpec]:
    """Draw 0 at rho = 100 of each split: one 1,200-step trajectory exporting every checkpoint."""
    return [
        RunSpec(s, SCREEN_DRAW, ARM, RECIPE, MAX_STEPS, CHECKPOINTS, MAX_STEPS)
        for s in SPLITS
    ]


def confirm_tasks(config: dict[str, Any]) -> list[RunSpec]:
    """All ten draws at rho = 100 of each split whose locked step adapts; needs a passed stop rule."""
    path = study_file(config, SELECTION_NAME)
    if not path.is_file():
        raise ValueError("no selection lock; run select first")
    if not read_json(path)["decision"]["passed"]:
        raise ValueError("the stop rule fired; confirmation is not run")
    lock = load_lock(config) or {}
    return [
        RunSpec(s, d, ARM, RECIPE, lock[s][1], (lock[s][1],), MAX_STEPS)
        for s in SPLITS
        if lock[s][1] != STEP0
        for d in range(N_DRAWS)
    ]


def phase_tasks(config: dict[str, Any], phase: str) -> list[RunSpec]:
    """Every GPU run of a phase, in array-index order."""
    return screen_tasks() if phase == "screen" else confirm_tasks(config)


def step0_check_file(config: dict[str, Any], split: int) -> Path:
    """The step-0 refit check of one split."""
    return study_file(config, f"step0_check_split={split}.json")


def compare_step0(
    refit_scores: Sequence[float], refit_index: int, stored: dict[str, Any]
) -> dict[str, Any]:
    """A CPU refit of the balanced MLR must reproduce exp-49's selected lambda and all nine validation BAs."""
    diff = 100.0 * float(
        np.max(np.abs(np.subtract(refit_scores, stored["val_scores"])))
    )
    index = int(stored["selected_index"])
    return {
        "refit_index": int(refit_index),
        "stored_index": index,
        "max_abs_diff_pp": diff,
        "passed": bool(refit_index == index and diff <= BA_TOLERANCE_PP),
    }


def _step0_dir(config: dict[str, Any], split: int) -> Path:
    return frozen_dir(config, split, ARM, "bs", 1.0, SCREEN_DRAW)


def check_step0(
    config: dict[str, Any], split: int, data: tuple[Any, ...]
) -> dict[str, Any]:
    """Refit exp-49's frozen BS of draw 0 on the cached features and compare (written once)."""
    path = step0_check_file(config, split)
    if path.is_file():
        return read_json(path)
    train_df, names, evals = data
    cache = cache_arm(config, (train_df, names), (split, SCREEN_DRAW, ARM))
    refit = fit_readout(cache.x, evals.val_x, cache, evals).selection
    stored = read_json(_step0_dir(config, split) / LAMBDA_NAME)
    payload = compare_step0(refit["val_scores"], refit["selected_index"], stored)
    write_json(path, payload)
    return payload


def _fit_missing(root: Path, cache: Any, evals: Any) -> int:
    """Balanced MLR of every exported checkpoint of a run that has no summary yet."""
    missing = [
        step
        for step in CHECKPOINTS
        if checkpoint_file(root, "ckpt", step).is_file()
        and not summary_path(root, step).is_file()
    ]
    for step in missing:
        _fit_checkpoint(root, step, cache, evals)
    return len(missing)


def sweep_split(
    config: dict[str, Any], split: int, draws: set[int] | None = None
) -> int:
    """Step-0 check, then the readout of every missing checkpoint; records a locked candidate's test run."""
    train_df, names, evals = load_split(config, split)
    if not check_step0(config, split, (train_df, names, evals))["passed"]:
        raise ValueError(f"split {split}: step-0 refit does not reproduce exp-49")
    lock = load_lock(config)
    locked = lock[split][1] if lock else STEP0
    fitted = 0
    for root, arm, _, draw in _finished_runs(config, split):
        if draws is not None and draw not in draws:
            continue
        cache = cache_arm(config, (train_df, names), (split, draw, arm))
        fitted += _fit_missing(root, cache, evals)
        if (
            locked != STEP0
            and checkpoint_file(root, "test", locked).is_file()
            and not record_done(config, split, draw, arm, "lora")
        ):
            data = (train_df, names, evals, cache)
            _write_candidate(config, (split, draw, arm), root, locked, data)
    return fitted


def candidate_scores(
    config: dict[str, Any], split: int
) -> dict[tuple[str, int], float]:
    """Validation BA (pp) of step 0 and of every screening checkpoint of a split."""
    root = run_root(config, split, ARM, RECIPE, SCREEN_DRAW)
    scores = {(RECIPE, STEP0): selected_val_ba(_step0_dir(config, split))}
    scores.update(
        {(RECIPE, t): selected_val_ba(summary_path(root, t)) for t in CHECKPOINTS}
    )
    return scores


def stop_decision(gains: dict[int, float]) -> dict[str, Any]:
    """Continue iff the selected candidates beat step 0 by >= 1 pp on average and in >= 2 splits."""
    mean_gain = float(np.mean(list(gains.values())))
    positive = sum(g > 0 for g in gains.values())
    return {
        "split_gain": {str(s): g for s, g in gains.items()},
        "mean_gain": mean_gain,
        "positive_splits": positive,
        "passed": bool(mean_gain >= STOP_MIN_GAIN_PP and positive >= STOP_MIN_SPLITS),
    }


def lock_selection(config: dict[str, Any]) -> Path:
    """Select per split, apply the stop rule, and write the lock (idempotent; a changed lock raises)."""
    checks = [step0_check_file(config, s) for s in SPLITS]
    if not all(p.is_file() and read_json(p)["passed"] for p in checks):
        raise ValueError("step-0 refit checks missing or failed; run mlr first")
    payload: dict[str, Any] = {"selected": {}, "scores": {}}
    gains = {}
    for split in SPLITS:
        scores = candidate_scores(config, split)
        recipe, step = choose(scores)
        gains[split] = scores[(recipe, step)] - scores[(RECIPE, STEP0)]
        payload["selected"][str(split)] = {"recipe": recipe, "step": step}
        payload["scores"][str(split)] = {str(t): v for (_, t), v in scores.items()}
    payload["decision"] = stop_decision(gains)
    path = study_file(config, SELECTION_NAME)
    if path.is_file() and read_json(path)["selected"] != payload["selected"]:
        raise ValueError(f"selection differs from the existing lock at {path}")
    write_json(path, payload)
    return path

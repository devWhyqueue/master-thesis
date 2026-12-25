"""Validation-only screen of the reweighting start and the update budget, and the start's lock.

One draw per split at ratio 100 with the full margin and learning-rate grid. The lock keeps the
latest start close to the best one; if a larger budget still helps there, no lock is written.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from imbalance_benchmark.common import output_root, write_json

from centre import N_SPLITS

from oko_readout.candidate import load_arm, load_shard

from ldam_readout import REPORT_DIR
from ldam_readout.train import Knobs, select_lr

__all__ = ["budget_gain", "choose_start", "load_lock", "lock_start", "run_screen"]


def _candidates(config: dict[str, Any]) -> list[tuple[float, int]]:
    screen = config["ldam"]["screen"]
    lockable = screen["starts"]
    base = [(start, 1) for start in sorted(lockable + screen["described_starts"])]
    return base + [(start, screen["budget_factor"]) for start in lockable]


def _path(config: dict[str, Any], split: int, start: float, factor: int) -> Path:
    root = output_root(config) / "screen" / f"split={split}"
    return root / f"start{start:g}_x{factor}.json"


def run_screen(config: dict[str, Any], split: int) -> int:
    """Fit the split's missing (start, budget) candidates and store their validation BA."""
    pending = [c for c in _candidates(config) if not _path(config, split, *c).is_file()]
    if not pending:
        return 0
    ctx, shard = load_shard(config, split, config["ldam"]["screen"]["draw"])
    arm = load_arm(ctx, shard, "r100")
    val_x = torch.from_numpy(np.asarray(ctx.evals.val_x)).float()
    for start, factor in pending:
        clock = time.perf_counter()
        rows = [
            select_lr(ctx, arm, val_x, Knobs(max_m, start, factor))[1]
            for max_m in config["ldam"]["max_m"]
        ]
        best = max(rows, key=lambda row: row["validation_ba"])
        seconds = time.perf_counter() - clock
        path = _path(config, split, start, factor)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {**best, "candidates": rows, "seconds": seconds})
    return len(pending)


def choose_start(scores: dict[float, float], tolerance: float) -> float:
    """Latest start whose mean validation BA is within ``tolerance`` of the best."""
    best = max(scores.values())
    return max(s for s, ba in scores.items() if round(best - ba, 10) <= tolerance)


def budget_gain(base: list[float], longer: list[float]) -> dict[str, float]:
    """Mean gain of the longer training in pp, and the number of splits where it is positive."""
    gains = np.subtract(longer, base)
    return {
        "mean_gain_pp": float(gains.mean()),
        "positive_splits": int((gains > 0).sum()),
    }


def _scores(config: dict[str, Any]) -> dict[tuple[float, int], list[float]]:
    scores = {}
    for candidate in _candidates(config):
        paths = [_path(config, split, *candidate) for split in range(N_SPLITS)]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ValueError(f"missing screen fits: {', '.join(missing)}")
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        scores[candidate] = [row["validation_ba"] for row in rows]
    return scores


def _screen_result(config: dict[str, Any]) -> dict[str, Any]:
    screen, scores = config["ldam"]["screen"], _scores(config)
    lockable = {start: float(np.mean(scores[start, 1])) for start in screen["starts"]}
    start = choose_start(lockable, screen["tolerance_pp"])
    budget = budget_gain(scores[start, 1], scores[start, screen["budget_factor"]])
    if (
        budget["mean_gain_pp"] >= screen["budget_gain_pp"]
        and budget["positive_splits"] >= screen["budget_splits"]
    ):
        raise ValueError(f"longer training still helps at start {start}: {budget}")
    return {
        "protocol": config["ldam"],
        "start": start,
        "budget": budget,
        "validation_ba": {f"start{s:g}_x{f}": ba for (s, f), ba in scores.items()},
    }


def _lock_path(config: dict[str, Any], report_dir: Path) -> Path:
    return report_dir / f"start_{config['dataset']['name']}.json"


def lock_start(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write the lock once; an existing lock must equal the recomputed one."""
    path, result = _lock_path(config, report_dir), _screen_result(config)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, result)
    elif json.loads(path.read_text(encoding="utf-8")) != result:
        raise ValueError(f"recomputed start differs from the lock {path}")
    return path


def load_lock(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> dict[str, Any]:
    """The locked start; refused if missing or written under another protocol."""
    path = _lock_path(config, report_dir)
    lock = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if lock.get("protocol") != config["ldam"]:
        raise ValueError(f"no usable start lock at {path}")
    return lock

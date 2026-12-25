"""Validation-only check of the number of sampled sets, and its lock.

Candidates are fitted on a few draws per split at ratio 100 with the smallest and largest k. The lock
keeps the smallest multiplier close to the largest one, or none if the set count still matters.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import output_root, write_json

from centre import N_SPLITS

from oko_readout import REPORT_DIR
from oko_readout.candidate import fit_candidate, load_arm, load_shard

__all__ = ["choose_multiplier", "load_lock", "lock_multiplier", "run_screen"]


def _candidates(config: dict[str, Any]) -> list[tuple[int, int]]:
    odd_counts = config["oko"]["odd_counts"]
    multipliers = config["oko"]["screen"]["multipliers"]
    return [(k, m) for k in (odd_counts[0], odd_counts[-1]) for m in multipliers]


def _path(
    config: dict[str, Any], shard: tuple[int, int], k: int, multiplier: int
) -> Path:
    split, draw = shard
    root = output_root(config) / "screen" / f"split={split}" / f"draw={draw}"
    return root / f"k{k}_m{multiplier}.json"


def run_screen(config: dict[str, Any], split: int, draw: int) -> int:
    """Fit the shard's missing set-count candidates and store their validation BA."""
    if draw not in config["oko"]["screen"]["draws"]:
        raise ValueError(f"draw {draw} is not part of the set-count check")
    where = (split, draw)
    pending = [c for c in _candidates(config) if not _path(config, where, *c).is_file()]
    if not pending:
        return 0
    ctx, shard = load_shard(config, split, draw)
    arm = load_arm(ctx, shard, "r100")
    for k, multiplier in pending:
        start = time.perf_counter()
        _, selection = fit_candidate(ctx, arm, k, multiplier)
        validation_ba = 100.0 * selection["val_scores"][selection["selected_index"]]
        seconds = time.perf_counter() - start
        path = _path(config, where, k, multiplier)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            path, {**selection, "validation_ba": validation_ba, "seconds": seconds}
        )
    return len(pending)


def choose_multiplier(
    scores: dict[int, dict[int, float]], tolerance: float
) -> int | None:
    """Smallest multiplier within ``tolerance`` of the largest for every k.

    ``None`` if the second largest is not: the set count has then not levelled off.
    """
    *smaller, largest = sorted(next(iter(scores.values())))
    sufficient = [
        m
        for m in smaller
        if all(round(by[largest] - by[m], 10) <= tolerance for by in scores.values())
    ]
    return min(sufficient) if smaller[-1] in sufficient else None


def _screen_result(config: dict[str, Any]) -> dict[str, Any]:
    screen = config["oko"]["screen"]
    shards = [(s, d) for s in range(N_SPLITS) for d in screen["draws"]]
    runs: dict[int, dict[int, list[float]]] = {}
    for k, multiplier in _candidates(config):
        paths = [_path(config, shard, k, multiplier) for shard in shards]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ValueError(f"missing set-count fits: {', '.join(missing)}")
        stored = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        runs.setdefault(k, {})[multiplier] = [row["validation_ba"] for row in stored]
    scores = {
        k: {m: float(np.mean(v)) for m, v in by.items()} for k, by in runs.items()
    }
    return {
        "protocol": config["oko"],
        "multiplier": choose_multiplier(scores, screen["tolerance_pp"]),
        "validation_ba": {
            str(k): {str(m): v for m, v in by.items()} for k, by in scores.items()
        },
        "runs": {str(k): {str(m): v for m, v in by.items()} for k, by in runs.items()},
    }


def _lock_path(config: dict[str, Any], report_dir: Path) -> Path:
    return report_dir / f"set_count_{config['dataset']['name']}.json"


def lock_multiplier(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write the lock once; an existing lock must equal the recomputed one."""
    path, result = _lock_path(config, report_dir), _screen_result(config)
    if not path.is_file():
        write_json(path, result)
    elif json.loads(path.read_text(encoding="utf-8")) != result:
        raise ValueError(f"recomputed set count differs from the lock {path}")
    return path


def load_lock(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> dict[str, Any]:
    """The locked set count; refused if missing, from another protocol or without a choice."""
    path = _lock_path(config, report_dir)
    lock = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if lock.get("protocol") != config["oko"] or lock.get("multiplier") is None:
        raise ValueError(f"no usable set-count lock at {path}")
    return lock

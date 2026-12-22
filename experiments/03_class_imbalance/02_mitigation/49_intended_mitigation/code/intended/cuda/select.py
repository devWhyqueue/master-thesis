"""Joint validation-only choice of CUDA's (learning rate, probability) per arm and shard, and its lock.

Only validation patient-macro BA is read. Ties prefer the lower probability, then the lower
rate. The lock file is written once, before any test score is computed; later stages recompute
the choice and refuse to run if it no longer matches the lock.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from imbalance_benchmark.common import read_run_record, write_json

from analyze.paths import Shard, shard_keys

from intended import ARMS, REPORT_DIR, cuda_paths
from intended.cuda import (
    PROBABILITIES,
    PROTOCOL,
    arm_rates,
    candidate_dir,
    is_complete,
)

__all__ = [
    "choose",
    "load_selection",
    "lock_path",
    "lock_selection",
    "select_dataset",
]

Knobs = tuple[float, float]


def choose(scores: dict[Knobs, float]) -> Knobs:
    """Best validation BA; ties go to the lower probability, then the lower rate."""
    return max(scores, key=lambda k: (round(scores[k], 10), -k[1], -k[0]))


def _validation_ba(directory: Path) -> float:
    record = read_run_record(directory, splits=("validation",), array_fields=())
    if record is None:
        raise ValueError(f"missing run record at {directory}")
    endpoints = record["splits"]["validation"]["endpoints"]
    return float(endpoints["patient_macro_balanced_accuracy"])


def _shard_scores(
    paths: dict[int, dict[str, Path]], arm: str, shard: Shard
) -> dict[Knobs, float]:
    split, draw = shard
    dirs = {
        (rate, p): candidate_dir(paths[split], arm, rate, p, draw)
        for rate in arm_rates(arm)
        for p in PROBABILITIES
    }
    missing = [str(d) for d in dirs.values() if not is_complete(d)]
    if missing:
        raise ValueError(
            f"{len(missing)} incomplete CUDA candidates:\n" + "\n".join(missing)
        )
    return {knobs: _validation_ba(directory) for knobs, directory in dirs.items()}


def select_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Every arm's per-shard choice with its validation BA, keyed ``"split-draw"``."""
    paths = cuda_paths(config)
    selection: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        selection[arm] = {}
        for shard in shard_keys():
            scores = _shard_scores(paths, arm, shard)
            rate, p = choose(scores)
            selection[arm][f"{shard[0]}-{shard[1]}"] = {
                "lr": rate,
                "p": p,
                "validation_ba": scores[(rate, p)],
            }
    return {
        "protocol": PROTOCOL,
        "dataset": config["dataset"]["name"],
        "rule": "max validation BA; ties: lower p, then lower lr",
        "grid": {
            arm: {"lr": list(arm_rates(arm)), "p": list(PROBABILITIES)} for arm in ARMS
        },
        "selection": selection,
    }


def lock_path(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """The dataset's selection lock file."""
    return report_dir / f"cuda_v2_selection_{config['dataset']['name']}.json"


def lock_selection(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write the lock once; an existing lock must equal the recomputed choice."""
    path = lock_path(config, report_dir)
    payload = select_dataset(config)
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"recomputed selection differs from the lock {path}")
        return path
    write_json(path, payload)
    return path


def load_selection(
    config: dict[str, Any], report_dir: Path = REPORT_DIR
) -> dict[str, dict[Shard, Knobs]]:
    """The locked ``arm -> shard -> (rate, p)``; refused if missing or stale."""
    path = lock_path(config, report_dir)
    if not path.is_file():
        raise ValueError(f"no CUDA selection lock at {path}; run select-cuda first")
    locked = json.loads(path.read_text(encoding="utf-8"))
    if locked != select_dataset(config):
        raise ValueError(f"recomputed selection differs from the lock {path}")
    return {
        arm: {
            _shard(key): (float(v["lr"]), float(v["p"])) for key, v in by_shard.items()
        }
        for arm, by_shard in locked["selection"].items()
    }


def _shard(key: str) -> Shard:
    split, draw = key.split("-")
    return int(split), int(draw)

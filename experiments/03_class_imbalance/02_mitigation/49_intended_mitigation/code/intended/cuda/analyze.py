"""Corrected-CUDA inputs of the exp-49 analysis: locked winners, secondary contrasts, exposure.

The main comparison measures corrected CUDA against the shared logistic-regression CE. The
secondary contrasts separate augmentation (CUDA minus matched AdamW CE at the same rate),
optimization (matched AdamW CE minus logistic CE) and implementation (corrected minus exp-45's
rule), and give the remaining gap to balanced sampling.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from prevalence.fit import class_permutation

from analyze.paths import Shard

from intended import ARMS, REPORT_DIR, cuda_paths
from intended.cuda import (
    PROBABILITIES,
    arm_rates,
    candidate_dir,
    is_complete,
    matched_dir,
    read_sidecar,
)
from intended.cuda.select import load_selection

__all__ = [
    "cuda_dirs",
    "cuda_summaries",
    "exposure",
    "secondary",
    "selection_summary",
]

THIRDS = ("head", "middle", "tail")


def cuda_dirs(
    config: dict[str, Any], report_dir: Path = REPORT_DIR
) -> dict[str, dict[Shard, Path]]:
    """Locked CUDA winners and their matched CE runs, labelled ``cuda:<arm>``, ``ce_matched:<arm>``."""
    selection = load_selection(config, report_dir)
    paths = cuda_paths(config)
    dirs: dict[str, dict[Shard, Path]] = {}
    for arm in ARMS:
        chosen = selection[arm]
        dirs[f"cuda:{arm}"] = {
            (s, d): candidate_dir(paths[s], arm, *chosen[(s, d)], d) for s, d in chosen
        }
        dirs[f"ce_matched:{arm}"] = {
            (s, d): matched_dir(paths[s], arm, d) for s, d in chosen
        }
    missing = [
        str(d) for by in dirs.values() for d in by.values() if not is_complete(d)
    ]
    if missing:
        raise ValueError(f"{len(missing)} CUDA records missing:\n" + "\n".join(missing))
    _check_matched_rates(dirs)
    return dirs


def cuda_summaries(
    config: dict[str, Any],
    dirs: dict[str, dict[Shard, Path]],
    n_classes: int,
    report_dir: Path,
) -> dict[str, Any]:
    """Selection counts and curriculum exposure of the locked CUDA runs."""
    return {
        "cuda_selection": selection_summary(config, report_dir),
        "cuda_exposure": exposure(dirs, n_classes),
    }


def _check_matched_rates(dirs: dict[str, dict[Shard, Path]]) -> None:
    """Every matched CE ran at its shard's selected CUDA rate, unaugmented."""
    for arm in ARMS:
        for shard, directory in dirs[f"ce_matched:{arm}"].items():
            matched = read_sidecar(directory)
            chosen = read_sidecar(dirs[f"cuda:{arm}"][shard])
            if matched["lr"] != chosen["lr"] or matched["p"] != 0.0:
                raise ValueError(
                    f"matched CE at {directory} is not at the selected rate"
                )


def secondary(dists: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Augmentation, optimizer and implementation parts of CUDA's gap, and own CE damages."""
    result = {name: dists[a] - dists[b] for name, (a, b) in _pairs().items()}
    for name, label in (("D_matched", "ce_matched"), ("D_sgd_original", "sgd_ce")):
        result[name] = dists[f"{label}:r1"] - dists[f"{label}:r100"]
    return result


def _pairs() -> dict[str, tuple[str, str]]:
    pairs = {}
    for arm in ARMS:
        pairs[f"augmentation_{arm}"] = (f"cuda:{arm}", f"ce_matched:{arm}")
        pairs[f"optimizer_{arm}"] = (f"ce_matched:{arm}", f"ce:{arm}")
        pairs[f"implementation_{arm}"] = (f"cuda:{arm}", f"sgd_cuda:{arm}")
    pairs["minus_bs_r100"] = ("cuda:r100", "bs:r100")
    return pairs


def selection_summary(
    config: dict[str, Any], report_dir: Path = REPORT_DIR
) -> dict[str, Any]:
    """Joint and marginal winner counts per arm, with grid-boundary counts."""
    selection = load_selection(config, report_dir)
    summary: dict[str, Any] = {}
    for arm in ARMS:
        knobs = list(selection[arm].values())
        rates = Counter(f"{r:g}" for r, _ in knobs)
        probabilities = Counter(f"{p:g}" for _, p in knobs)
        summary[arm] = {
            "joint": dict(Counter(f"lr={r:g},p={p:g}" for r, p in knobs)),
            "lr": dict(rates),
            "p": dict(probabilities),
            "lr_at_boundary": sum(
                r in (arm_rates(arm)[0], arm_rates(arm)[-1]) for r, _ in knobs
            ),
            "p_at_boundary": sum(
                p in (PROBABILITIES[0], PROBABILITIES[-1]) for _, p in knobs
            ),
        }
    return summary


def _run_exposure(directory: Path, groups: list[np.ndarray]) -> dict[str, float]:
    sidecar = read_sidecar(directory)
    curriculum = sidecar["curriculum"]
    levels = np.array([h["levels"] for h in curriculum["history"]], dtype=np.float64)
    seen = np.asarray(curriculum["seen"], dtype=np.float64)
    augmented = np.asarray(curriculum["augmented"], dtype=np.float64)
    row = {"augmented_fraction": float(augmented.sum() / seen.sum())}
    for name, idx in zip(THIRDS, groups):
        row[f"level_{name}"] = float(levels[:, idx].mean())
        row[f"final_{name}"] = float(levels[-1, idx].mean())
        row[f"augmented_{name}"] = float(augmented[idx].sum() / seen[idx].sum())
    row["seconds"] = float(sidecar["resources"]["seconds"])
    return row


def exposure(dirs: dict[str, dict[Shard, Path]], n_classes: int) -> dict[str, Any]:
    """Mean curriculum level and augmented share by assigned-rank third, per arm; GPU models used."""
    result: dict[str, Any] = {}
    for arm in ARMS:
        by_shard = dirs[f"cuda:{arm}"]
        rows = [
            _run_exposure(
                by_shard[(s, d)], np.array_split(class_permutation(s, d, n_classes), 3)
            )
            for s, d in by_shard
        ]
        result[arm] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    devices = Counter(
        read_sidecar(directory)["hardware"]["device"]
        for label, by_shard in dirs.items()
        for directory in by_shard.values()
    )
    result["devices_selected_runs"] = dict(devices)
    return result

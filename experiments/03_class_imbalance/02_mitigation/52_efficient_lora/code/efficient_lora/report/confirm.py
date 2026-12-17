"""Bootstrap confirmation of the locked recipe over all 30 draws at both ratios (after a passed gate).

Reuses exp-49's paired design (exp-45 ``_Design``: shared test-patient bootstrap contexts,
canonical class order, one set of draw weights, 10,000 replicates) and its material rule
(point >= 1 pp, lower bound > 0). The original-LoRA reference must reproduce issue #12's pooled
estimates before any contrast is computed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import read_run_record

from analyze.bootstrap import selected_ba, selected_thirds
from analyze.paths import shard_keys

from centre.analyze import pooled

from lora_ablation.analyze import _Design

from intended.analyze import _interval, share_summary, summarize
from intended.fit_lr import LAMBDA_NAME

from efficient_lora import REFERENCE_POINTS, frozen_dir, record_dir, run_root
from efficient_lora.readout.reference import BA_TOLERANCE_PP
from efficient_lora.report.pilot import read_json as _read
from efficient_lora.report.pilot import reference_summary as _reference
from efficient_lora.report.pilot import val_ba
from efficient_lora.selection import load_lock, summary_path

__all__ = ["confirmation"]


def _locate(config: dict[str, Any], label: str, s: int, d: int) -> Path:
    method, arm = label.split(":")
    if method in ("lora", "ref"):
        return record_dir(config, s, arm, method, d)
    return frozen_dir(config, s, arm, method, 1.0 if method == "bs" else None, d)


def _dirs(config: dict[str, Any]) -> dict[str, dict[tuple[int, int], Path]]:
    labels = [
        "lora:r1",
        "lora:r100",
        "ref:r1",
        "ref:r100",
        "ce:r1",
        "ce:r100",
        "bs:r100",
    ]
    return {
        label: {(s, d): _locate(config, label, s, d) for s, d in shard_keys()}
        for label in labels
    }


def _labels(directory: Path) -> np.ndarray:
    record = (
        read_run_record(directory, splits=("test",), array_fields=("labels",)) or {}
    )
    return np.asarray(record["splits"]["test"]["labels"])


def _require_paired(dirs: dict[str, dict[tuple[int, int], Path]]) -> None:
    for shard in shard_keys():
        reference = _labels(dirs["ce:r100"][shard])
        for label, by_shard in dirs.items():
            if not np.array_equal(_labels(by_shard[shard]), reference):
                raise ValueError(
                    f"shard {shard}: {label} test labels differ from the frozen CE record"
                )


def _check_reference(dists: dict[str, np.ndarray]) -> dict[str, float]:
    found = {label: float(dists[label][0]) for label in REFERENCE_POINTS}
    for label, point in found.items():
        if abs(point - REFERENCE_POINTS[label]) > BA_TOLERANCE_PP:
            raise ValueError(
                f"{label} = {point} does not reproduce issue #12's {REFERENCE_POINTS[label]}"
            )
    return found


def _blocks(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    d = dists["ce:r1"] - dists["ce:r100"]
    methods = {}
    for m in ("lora", "ref"):
        r, g = dists[f"{m}:r100"] - dists["ce:r100"], dists[f"{m}:r1"] - dists["ce:r1"]
        methods[m] = {
            "R": summarize(r),
            "share": share_summary(r / d),
            "G": summarize(g),
            "R_minus_G": summarize(r - g),
        }
    r = dists["bs:r100"] - dists["ce:r100"]
    methods["bs"] = {
        "R": summarize(r),
        "share": share_summary(r / d),
        "G_by_construction": True,
    }
    paired = {
        "lora_minus_ref:r100": summarize(dists["lora:r100"] - dists["ref:r100"]),
        "lora_minus_ref:r1": summarize(dists["lora:r1"] - dists["ref:r1"]),
        "lora_minus_bs:r100": summarize(dists["lora:r100"] - dists["bs:r100"]),
        "lora_minus_bs:r1": summarize(dists["lora:r1"] - dists["ce:r1"]),
    }
    return {"D": summarize(d), "methods": methods, "paired": paired}


def _train_val(dirs: dict[str, dict[tuple[int, int], Path]]) -> dict[str, Any]:
    rows = {
        label: [_read(p / LAMBDA_NAME) for p in dirs[label].values()]
        for label in ("lora:r1", "lora:r100", "ref:r1", "ref:r100")
    }
    return {
        label: {
            "train_ba": float(np.mean([r["train_ba"] for r in stored])),
            "val_ba": float(np.mean([val_ba(r) for r in stored])),
        }
        for label, stored in rows.items()
    }


def _drift(
    config: dict[str, Any], lock: dict[int, tuple[str, int]]
) -> dict[str, float]:
    roots = [
        (run_root(config, s, a, lock[s][0], d), lock[s][1])
        for s, d in shard_keys()
        for a in ("r1", "r100")
    ]
    rows = [_read(summary_path(root, step))["drift"] for root, step in roots]
    parts = [
        (part, k) for part in ("train", "val") for k in ("mean_cosine", "mean_rel_l2")
    ]
    return {
        f"{part}_{k}": float(np.mean([r[part][k] for r in rows])) for part, k in parts
    }


def _distributions(
    config: dict[str, Any], dirs: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    design = _Design(config)
    k = len(design.names)
    dists = {
        label: pooled(selected_ba(by, design.ctxs, design.perms, k), design.weights)
        for label, by in dirs.items()
    }
    thirds = {label: selected_thirds(by, design.ctxs, k) for label, by in dirs.items()}
    return dists, {"replicates": design.ctxs[0].n_replicates - 1, "thirds": thirds}


def confirmation(config: dict[str, Any]) -> dict[str, Any]:
    """Paired bootstrap of all 30 draws at both ratios: BA, R, R/D, G, R - G, paired contrasts, thirds."""
    lock = load_lock(config)
    if lock is None:
        raise ValueError("no selection lock")
    dirs = _dirs(config)
    _require_paired(dirs)
    dists, extra = _distributions(config, dirs)
    blocks = _blocks(dists)
    paired = blocks["paired"]
    return {
        "reference_reproduced": _check_reference(dists),
        "ba": {label: _interval(v) for label, v in dists.items()},
        **blocks,
        **extra,
        "train_val": _train_val(dirs),
        "drift_lora": _drift(config, lock),
        "drift_ref": {
            a: _reference(config, a, list(range(10))) for a in ("r1", "r100")
        },
        "decision": {
            "adopt": paired["lora_minus_ref:r100"]["verdict"] == "material",
            "beats_frozen_bs": paired["lora_minus_bs:r100"]["verdict"] == "material",
        },
    }

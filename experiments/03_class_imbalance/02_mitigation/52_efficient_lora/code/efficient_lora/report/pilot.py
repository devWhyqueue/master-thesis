"""Validation-only pilot findings: learning curves, selection, gate, references, measured GPU cost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import output_root

from intended.fit_lr import LAMBDA_NAME

from efficient_lora import (
    AUDIT_NAME,
    CHECKPOINTS,
    RECIPES,
    record_dir,
    run_root,
    study_file,
)
from efficient_lora.selection import GATE_NAME, SELECTION_NAME, summary_path

__all__ = ["costs", "pilot", "read_json", "reference_summary", "val_ba"]

_SPLITS = (0, 1, 2)
_AUDIT_FIELDS = ("seconds", "train_seconds", "extract_seconds", "device", "peak_gpu_mb")


def read_json(path: Path) -> dict[str, Any]:
    """Parse one JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def val_ba(stored: dict[str, Any]) -> float:
    """Validation BA (pp) at the selected lambda of a summary or ``lambda.json``."""
    return 100.0 * float(stored["val_scores"][stored["selected_index"]])


def _point(root: Path, step: int) -> dict[str, Any]:
    stored = read_json(summary_path(root, step))
    keys = ("train_ba", "head_val_ba", "drift")
    return {"val_ba": val_ba(stored), **{k: stored[k] for k in keys}}


def _curves(config: dict[str, Any]) -> dict[str, Any]:
    """Per split, recipe and checkpoint of the draw-0 screening runs: readout BAs and drift."""
    return {
        f"{s}_{r}": {
            str(t): _point(run_root(config, s, "r100", r, 0), t) for t in CHECKPOINTS
        }
        for s in _SPLITS
        for r in RECIPES
    }


def reference_summary(
    config: dict[str, Any], arm: str, draws: list[int]
) -> dict[str, float]:
    """Mean validation/training BA and drift of the original-LoRA matched readout."""
    rows = [
        read_json(record_dir(config, s, arm, "ref", d) / LAMBDA_NAME)
        for s in _SPLITS
        for d in draws
    ]
    return {
        "val_ba": float(np.mean([val_ba(r) for r in rows])),
        "train_ba": float(np.mean([r["train_ba"] for r in rows])),
        "drift_train_cosine": float(
            np.mean([r["drift"]["train"]["mean_cosine"] for r in rows])
        ),
        "drift_val_cosine": float(
            np.mean([r["drift"]["val"]["mean_cosine"] for r in rows])
        ),
    }


def _runs(config: dict[str, Any]) -> list[dict[str, Any]]:
    paths = sorted(
        (output_root(config) / "lora").glob(f"split=*/*/draw_*/{AUDIT_NAME}")
    )
    return [
        {**read_json(p)["spec"], **{k: read_json(p)[k] for k in _AUDIT_FIELDS}}
        for p in paths
    ]


def costs(config: dict[str, Any]) -> dict[str, Any]:
    """Measured GPU seconds and optimizer steps, plus per-step and per-run rates for projection."""
    runs = _runs(config)
    restores = [
        read_json(p)
        for p in sorted(
            (output_root(config) / "lora").glob("split=*/*/draw_*/restore_*.json")
        )
    ]
    per_step = [r["train_seconds"] / r["stop"] for r in runs]
    overhead = [r["seconds"] - r["train_seconds"] for r in runs]
    return {
        "runs": runs,
        "training_runs": len(runs),
        "optimizer_steps": int(sum(r["stop"] for r in runs)),
        "gpu_seconds": float(
            sum(r["seconds"] for r in runs) + sum(r["seconds"] for r in restores)
        ),
        "restores": len(restores),
        "train_seconds_per_step": float(np.mean(per_step)) if runs else None,
        "overhead_seconds_per_run": float(np.mean(overhead)) if runs else None,
        "devices": sorted({r["device"] for r in runs}),
    }


def pilot(config: dict[str, Any]) -> dict[str, Any]:
    """Validation-only pilot findings."""
    gate = study_file(config, GATE_NAME)
    return {
        "curves": _curves(config),
        "selection": read_json(study_file(config, SELECTION_NAME)),
        "gate": read_json(gate) if gate.is_file() else None,
        "reference_r100": reference_summary(config, "r100", [0, 1, 2]),
        "cost": costs(config),
    }

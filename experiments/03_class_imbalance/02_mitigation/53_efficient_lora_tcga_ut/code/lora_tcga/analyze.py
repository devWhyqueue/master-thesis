"""Screening summary always, and the paired-bootstrap confirmation only after a passed stop rule.

The confirmation reuses exp-52's paired design (exp-45 ``_Design``, 10,000 replicates, exp-49's
material rule) against exp-49's frozen CE and BS records at rho = 100. A split whose lock is step 0
contributes frozen BS (same features, same readout). Frozen BS must reproduce exp-49's TCGA-UT values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from imbalance_benchmark.common import write_json

from analyze.paths import shard_keys

from intended.analyze import _interval, share_summary, summarize

from efficient_lora import frozen_dir, record_dir, run_root, study_file
from efficient_lora.readout.reference import BA_TOLERANCE_PP
from efficient_lora.report.confirm import _distributions, _require_paired
from efficient_lora.report.pilot import _point, costs
from efficient_lora.selection import SELECTION_NAME, load_lock

from lora_tcga import (
    ARM,
    CHECKPOINTS,
    EXP49_ANALYSIS,
    RECIPE,
    REPORT_DIR,
    SCREEN_DRAW,
    SPLITS,
    STEP0,
)
from lora_tcga.report import render
from lora_tcga.screen import read_json, step0_check_file

__all__ = ["confirmation", "exp49_bs", "run_analyze", "screening"]


def exp49_bs() -> dict[str, Any]:
    """exp-49's TCGA-UT damage and frozen BS recovery and share (the slide's value on a stop)."""
    tcga = read_json(EXP49_ANALYSIS)["datasets"]["tcga_ut"]
    bs = tcga["methods"]["bs"]
    return {"D": tcga["baseline"]["D"], "R": bs["R"], "share": bs["share"]}


def screening(config: dict[str, Any]) -> dict[str, Any]:
    """Draw-0 validation curves, step-0 checks, selection with the stop rule, and measured GPU cost."""
    return {
        "curves": {
            str(s): {
                str(t): _point(run_root(config, s, ARM, RECIPE, SCREEN_DRAW), t)
                for t in CHECKPOINTS
            }
            for s in SPLITS
        },
        "step0_check": {str(s): read_json(step0_check_file(config, s)) for s in SPLITS},
        "selection": read_json(study_file(config, SELECTION_NAME)),
        "cost": costs(config),
    }


def _dirs(config: dict[str, Any]) -> dict[str, dict[tuple[int, int], Path]]:
    lock = load_lock(config) or {}

    def lora(s: int, d: int) -> Path:
        """The locked LoRA record, or frozen BS where step 0 was selected."""
        if lock[s][1] == STEP0:
            return frozen_dir(config, s, ARM, "bs", 1.0, d)
        return record_dir(config, s, ARM, "lora", d)

    keys = shard_keys()
    return {
        "lora:r100": {(s, d): lora(s, d) for s, d in keys},
        "ce:r1": {(s, d): frozen_dir(config, s, "r1", "ce", None, d) for s, d in keys},
        "ce:r100": {(s, d): frozen_dir(config, s, ARM, "ce", None, d) for s, d in keys},
        "bs:r100": {(s, d): frozen_dir(config, s, ARM, "bs", 1.0, d) for s, d in keys},
    }


def confirmation(config: dict[str, Any]) -> dict[str, Any]:
    """Paired bootstrap at rho = 100 over 30 draws: BA, D, R and R/D of LoRA + MLR and BS, LoRA minus BS."""
    dirs = _dirs(config)
    _require_paired(dirs)
    dists, extra = _distributions(config, dirs)
    d = dists["ce:r1"] - dists["ce:r100"]
    methods = {}
    for m in ("lora", "bs"):
        r = dists[f"{m}:r100"] - dists["ce:r100"]
        methods[m] = {"R": summarize(r), "share": share_summary(r / d)}
    reference = exp49_bs()
    found = {"D": float(d[0]), "R": float(methods["bs"]["R"]["point"])}
    for key, value in found.items():
        if abs(value - reference[key]["point"]) > BA_TOLERANCE_PP:
            raise ValueError(f"frozen BS {key} = {value} does not reproduce exp-49")
    return {
        "bs_reproduced": found,
        "ba": {label: _interval(v) for label, v in dists.items()},
        "D": summarize(d),
        "methods": methods,
        "lora_minus_bs": summarize(dists["lora:r100"] - dists["bs:r100"]),
        **extra,
    }


def run_analyze(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` (screening, confirmation if the stop rule passed, exp-49 BS) and render."""
    screen = screening(config)
    passed = screen["selection"]["decision"]["passed"]
    analysis = {
        "screening": screen,
        "confirmation": confirmation(config) if passed else None,
        "exp49_bs": exp49_bs(),
    }
    write_json(report_dir / "analysis.json", analysis)
    render(analysis, report_dir)
    return report_dir / "analysis.json"

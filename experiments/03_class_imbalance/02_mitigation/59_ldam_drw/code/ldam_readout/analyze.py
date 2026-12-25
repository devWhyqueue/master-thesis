"""Paired bootstrap of LDAM-DRW against exp-49's frozen CE, balanced sampling and the control.

exp-49's D and R of balanced sampling must reproduce within 0.01 pp before any contrast is
written. Design, intervals, the material rule and the scaled-NLL margin are exp-57's.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import write_json

from efficient_lora.report.confirm import _distributions

from gcl_bracs.analyze import Dirs, alignment
from gcl_bracs.records import read_json

from intended import ARMS, DATASETS
from intended.analyze import _interval, summarize
from intended.fit_lr import LAMBDA_NAME

from oko_readout.analyze import (
    EXP49_ANALYSIS,
    _quality,
    _study_dirs,
    check_references,
    contrasts,
    quality_summary,
)

from ldam_readout import CONTROL, METHOD, REPORT_DIR
from ldam_readout.report import render
from ldam_readout.screen import load_lock

__all__ = ["control_contrasts", "fit_summary", "run_analyze", "write_tables"]


def control_contrasts(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    """Effect of the loss (LDAM-DRW - control) and cost of the head (control - CE) per ratio."""
    pairs = {"loss": (METHOD, CONTROL), "head": (CONTROL, "ce")}
    return {
        f"{name}:{arm}": summarize(dists[f"{own}:{arm}"] - dists[f"{reference}:{arm}"])
        for name, (own, reference) in pairs.items()
        for arm in ARMS
    }


def _frequencies(values: list[float], grid: list[float]) -> dict[str, Any]:
    counts = Counter(f"{value:g}" for value in values)
    edges = sum(value in (grid[0], grid[-1]) for value in values)
    return {"counts": dict(counts), "edge_hits": edges}


def fit_summary(dirs: Dirs, protocol: dict[str, Any], start: float) -> dict[str, Any]:
    """Selected knobs and grid-edge hits per label; refuses fits with another start."""
    summary = {}
    for arm in ARMS:
        for method, expected in ((METHOD, start), (CONTROL, 1.0)):
            label = f"{method}:{arm}"
            rows = [read_json(p / LAMBDA_NAME) for p in dirs[label].values()]
            if {row["start"] for row in rows} != {expected}:
                raise ValueError(f"{label} fits do not use the start {expected}")
            knobs = {"lr": [row["selected_lr"] for row in rows]}
            if method == METHOD:
                knobs["max_m"] = [row["max_m"] for row in rows]
            summary[label] = {
                knob: _frequencies(values, protocol[knob])
                for knob, values in knobs.items()
            }
    return summary


def _analyze_dataset(config: dict[str, Any], report_dir: Path) -> dict[str, Any]:
    lock = load_lock(config, report_dir)
    dirs = _study_dirs(config, {METHOD: config["ldam"]["max_m"], CONTROL: [None]})
    checks = {
        "alignment": alignment(dirs),
        "fits": fit_summary(dirs, config["ldam"], lock["start"]),
    }
    dists, extra = _distributions(config, dirs)
    published = read_json(EXP49_ANALYSIS)["datasets"][config["dataset"]["name"]]
    return {
        "exp49_reproduced": check_references(dists, published),
        **checks,
        **extra,
        "ba": {label: _interval(value) for label, value in dists.items()},
        **contrasts(dists, METHOD),
        "control": control_contrasts(dists),
        "quality": quality_summary(_quality(config, dirs, METHOD), METHOD),
        "screen": {key: lock[key] for key in ("start", "budget", "validation_ba")},
    }


def run_analyze(configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` and ``results.tex`` for exactly both datasets."""
    if sorted(c["dataset"]["name"] for c in configs) != sorted(DATASETS):
        raise ValueError("analysis needs both datasets: bracs and tcga_ut")
    datasets = {c["dataset"]["name"]: _analyze_dataset(c, report_dir) for c in configs}
    write_json(report_dir / "analysis.json", {"datasets": datasets})
    return write_tables(report_dir)


def write_tables(report_dir: Path = REPORT_DIR) -> Path:
    """Render ``results.tex`` from the stored ``analysis.json``."""
    path = report_dir / "results.tex"
    text = render(read_json(report_dir / "analysis.json"))
    path.write_text(text, encoding="utf-8", newline="\n")
    return path

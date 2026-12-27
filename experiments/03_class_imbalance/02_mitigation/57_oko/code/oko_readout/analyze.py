"""Paired bootstrap of OKO against exp-49's frozen CE and balanced sampling.

exp-49's D and R of balanced sampling must reproduce within 0.01 pp before any contrast is
written. Design, intervals and the material rule (point >= 1 pp, lower bound > 0) are exp-49's;
the temperature-scaled NLL uses exp-46's margin and three-way decision.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import REPO_ROOT, write_json

from analyze.bootstrap import quality_distributions

from centre.analyze import pooled

from efficient_lora.readout.reference import BA_TOLERANCE_PP
from efficient_lora.report.confirm import _distributions

from gcl_bracs.analyze import Dirs, _block, alignment
from gcl_bracs.records import read_json

from intended import ARMS, DATASETS, lr_paths
from intended.analyze import _interval, _selected_dirs, _specs, share_summary, summarize
from intended.fit_lr import LAMBDA_NAME

from lora_ablation.analyze import _Design

from ts_nll.analyze import verdict

from oko_readout import METHOD, REPORT_DIR, intended_config
from oko_readout.report import render
from oko_readout.screen import load_lock

__all__ = [
    "check_references",
    "contrasts",
    "fit_summary",
    "quality_summary",
    "run_analyze",
    "write_tables",
]

EXP49_ANALYSIS = (
    REPO_ROOT / "experiments/03_class_imbalance/02_mitigation"
    "/49_intended_mitigation/report/analysis.json"
)
NLL_MARGIN = 0.05
_EXP49_LABELS = ("ce:r1", "ce:r100", "bs:r100")


def _study_dirs(
    config: dict[str, Any], grids: dict[str, list[float | None]] | None = None
) -> Dirs:
    """Validation-selected record per label and shard: exp-49's CE and BS, and OKO or ``grids``."""
    exp49 = _specs(intended_config(config))
    specs = {label: exp49[label] for label in _EXP49_LABELS}
    grids = grids or {METHOD: config["oko"]["odd_counts"]}
    grid = {"mitigation": {"grid": {arm: {"lr": grids} for arm in ARMS}}}
    for arm in ARMS:
        for method in grids:
            specs[f"{method}:{arm}"] = (grid, lr_paths(config), arm, "lr", method)
    return _selected_dirs(specs)[1]


def check_references(
    dists: dict[str, np.ndarray], published: dict[str, Any]
) -> dict[str, float]:
    """exp-49's D and R of balanced sampling, reproduced within 0.01 pp."""
    ce = dists["ce:r100"][0]
    found = {
        "D": (dists["ce:r1"][0] - ce, published["baseline"]["D"]["point"]),
        "R_bs": (dists["bs:r100"][0] - ce, published["methods"]["bs"]["R"]["point"]),
    }
    for key, (value, expected) in found.items():
        if not abs(value - expected) <= BA_TOLERANCE_PP:
            raise ValueError(f"{key} = {value} does not reproduce {expected}")
    return {key: float(value) for key, (value, _) in found.items()}


def contrasts(dists: dict[str, np.ndarray], method: str = METHOD) -> dict[str, Any]:
    """D, the recovery blocks of ``method`` and balanced sampling, and their paired differences."""
    d = dists["ce:r1"] - dists["ce:r100"]
    r_bs = dists["bs:r100"] - dists["ce:r100"]
    difference = dists[f"{method}:r100"] - dists["bs:r100"]
    gain = dists[f"{method}:r1"] - dists["ce:r1"]
    return {
        "D": summarize(d),
        method: _block(dists, method),
        "bs": {"R": summarize(r_bs), "share": share_summary(r_bs / d)},
        "paired": {
            f"{method}_minus_bs": summarize(difference),
            f"{method}_minus_bs_specific": summarize(difference - gain),
        },
    }


def quality_summary(
    quality: dict[str, dict[str, np.ndarray]], method: str = METHOD
) -> dict[str, Any]:
    """Raw and temperature-scaled NLL and ECE at ratio 100, and the differences to CE."""
    own, ce = quality[f"{method}:r100"], quality["ce:r100"]
    delta = {metric: own[metric] - ce[metric] for metric in own}
    return {
        "levels": {
            label: {metric: _interval(v) for metric, v in by.items()}
            for label, by in quality.items()
        },
        f"{method}_minus_ce": {metric: _interval(v) for metric, v in delta.items()},
        "nll_ts_verdict": verdict(delta["nll_ts"], NLL_MARGIN, 0.05),
    }


def fit_summary(dirs: Dirs, multiplier: int) -> dict[str, Any]:
    """Selected k and lambda per arm; refuses another set count or an unconverged choice."""
    summary = {}
    for arm in ARMS:
        rows = [read_json(p / LAMBDA_NAME) for p in dirs[f"{METHOD}:{arm}"].values()]
        if {row["multiplier"] for row in rows} != {multiplier}:
            raise ValueError(f"{arm} fits do not use the locked set count {multiplier}")
        if not all(row["converged"][row["selected_index"]] for row in rows):
            raise ValueError(f"a selected {arm} fit did not converge")
        summary[arm] = {
            "k": dict(Counter(str(row["k"]) for row in rows)),
            "lambda": dict(Counter(f"{row['selected_lambda']:g}" for row in rows)),
            "unconverged": sum(row["converged"].count(False) for row in rows),
        }
    return summary


def _quality(
    config: dict[str, Any], dirs: Dirs, method: str = METHOD
) -> dict[str, dict[str, np.ndarray]]:
    design = _Design(config)
    return {
        label: {
            metric: pooled(values, design.weights)
            for metric, values in quality_distributions(
                dirs[label], design.ctxs, len(design.names)
            ).items()
        }
        for label in ("ce:r100", "bs:r100", f"{method}:r100")
    }


def _analyze_dataset(config: dict[str, Any], report_dir: Path) -> dict[str, Any]:
    lock = load_lock(config, report_dir)
    dirs = _study_dirs(config)
    aligned = alignment(dirs)
    fits = fit_summary(dirs, lock["multiplier"])
    dists, extra = _distributions(config, dirs)
    published = read_json(EXP49_ANALYSIS)["datasets"][config["dataset"]["name"]]
    return {
        "exp49_reproduced": check_references(dists, published),
        "alignment": aligned,
        "replicates": extra["replicates"],
        "ba": {label: _interval(value) for label, value in dists.items()},
        **contrasts(dists),
        "thirds": extra["thirds"],
        "quality": quality_summary(_quality(config, dirs)),
        "fits": fits,
        "set_count": {key: lock[key] for key in ("multiplier", "validation_ba")},
    }


def run_analyze(configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` and ``results.tex`` for exactly both datasets."""
    if sorted(c["dataset"]["name"] for c in configs) != sorted(DATASETS):
        raise ValueError("analysis needs both datasets: bracs and tcga_ut")
    analysis = {
        "datasets": {
            c["dataset"]["name"]: _analyze_dataset(c, report_dir) for c in configs
        }
    }
    write_json(report_dir / "analysis.json", analysis)
    return write_tables(report_dir)


def write_tables(report_dir: Path = REPORT_DIR) -> Path:
    """Render ``results.tex`` from the stored ``analysis.json``."""
    path = report_dir / "results.tex"
    text = render(read_json(report_dir / "analysis.json"))
    path.write_text(text, encoding="utf-8", newline="\n")
    return path

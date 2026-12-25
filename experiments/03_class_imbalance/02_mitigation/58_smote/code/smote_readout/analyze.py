"""Paired bootstrap of SMOTE against exp-49's frozen CE and balanced sampling.

exp-49's D and R of balanced sampling must reproduce within 0.01 pp before any contrast is
written. Design, intervals and the material rule (point >= 1 pp, lower bound > 0) are exp-49's;
the temperature-scaled NLL uses exp-46's margin and three-way decision. SMOTE has no ratio-1
fit: equal classes need no synthetic rows, so its balanced gain G is zero by construction.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import write_json

from analyze.bootstrap import quality_distributions

from centre.analyze import pooled

from efficient_lora.report.confirm import _distributions

from gcl_bracs.analyze import Dirs, alignment
from gcl_bracs.records import read_json

from intended import DATASETS, lr_paths
from intended.analyze import _interval, _selected_dirs, _specs, share_summary, summarize
from intended.fit_lr import LAMBDA_NAME

from lora_ablation.analyze import _Design

from oko_readout import intended_config
from oko_readout.analyze import EXP49_ANALYSIS, NLL_MARGIN, check_references

from ts_nll.analyze import verdict

from smote_readout import ARM, METHOD, REPORT_DIR
from smote_readout.report import render

__all__ = [
    "contrasts",
    "fit_summary",
    "quality_summary",
    "run_analyze",
    "write_tables",
]

_SMOTE = f"{METHOD}:{ARM}"


def _study_dirs(config: dict[str, Any]) -> Dirs:
    """Validation-selected record per label and shard: exp-49's CE and BS, and SMOTE."""
    exp49 = _specs(intended_config(config))
    specs = {label: exp49[label] for label in ("ce:r1", "ce:r100", "bs:r100")}
    stage = {"lr": {METHOD: config["smote"]["neighbours"]}}
    grid = {"mitigation": {"grid": {ARM: stage}}}
    specs[_SMOTE] = (grid, lr_paths(config), ARM, "lr", METHOD)
    return _selected_dirs(specs)[1]


def contrasts(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    """D, recovery R and R/D of SMOTE and balanced sampling, and their paired difference."""
    ce = dists["ce:r100"]
    d = dists["ce:r1"] - ce
    recovery = {"bs": dists["bs:r100"] - ce, METHOD: dists[_SMOTE] - ce}
    return {
        "D": summarize(d),
        **{
            method: {"R": summarize(r), "share": share_summary(r / d)}
            for method, r in recovery.items()
        },
        "smote_minus_bs": summarize(dists[_SMOTE] - dists["bs:r100"]),
    }


def quality_summary(quality: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Raw and temperature-scaled NLL and ECE at ratio 100, and SMOTE's differences to CE."""
    smote, ce = quality[_SMOTE], quality["ce:r100"]
    delta = {metric: smote[metric] - ce[metric] for metric in smote}
    return {
        "levels": {
            label: {metric: _interval(v) for metric, v in by.items()}
            for label, by in quality.items()
        },
        "smote_minus_ce": {metric: _interval(v) for metric, v in delta.items()},
        "nll_ts_verdict": verdict(delta["nll_ts"], NLL_MARGIN, 0.05),
    }


def fit_summary(by_shard: dict[tuple[int, int], Path]) -> dict[str, Any]:
    """Frequencies of the selected k and lambda; refuses a selected fit that did not converge."""
    rows = [read_json(path / LAMBDA_NAME) for path in by_shard.values()]
    if not all(row["converged"][row["selected_index"]] for row in rows):
        raise ValueError("a selected fit did not converge")
    return {
        "k": dict(Counter(str(row["k"]) for row in rows)),
        "lambda": dict(Counter(f"{row['selected_lambda']:g}" for row in rows)),
        "unconverged": sum(row["converged"].count(False) for row in rows),
    }


def _quality(config: dict[str, Any], dirs: Dirs) -> dict[str, dict[str, np.ndarray]]:
    design = _Design(config)
    return {
        label: {
            metric: pooled(values, design.weights)
            for metric, values in quality_distributions(
                dirs[label], design.ctxs, len(design.names)
            ).items()
        }
        for label in ("ce:r100", "bs:r100", _SMOTE)
    }


def _analyze_dataset(config: dict[str, Any]) -> dict[str, Any]:
    dirs = _study_dirs(config)
    aligned = alignment(dirs)
    fits = fit_summary(dirs[_SMOTE])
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
    }


def run_analyze(configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` and ``results.tex`` for exactly both datasets."""
    if sorted(c["dataset"]["name"] for c in configs) != sorted(DATASETS):
        raise ValueError("analysis needs both datasets: bracs and tcga_ut")
    analysis = {
        "datasets": {c["dataset"]["name"]: _analyze_dataset(c) for c in configs}
    }
    write_json(report_dir / "analysis.json", analysis)
    return write_tables(report_dir)


def write_tables(report_dir: Path = REPORT_DIR) -> Path:
    """Render ``results.tex`` from the stored ``analysis.json``."""
    path = report_dir / "results.tex"
    text = render(read_json(report_dir / "analysis.json"))
    path.write_text(text, encoding="utf-8", newline="\n")
    return path

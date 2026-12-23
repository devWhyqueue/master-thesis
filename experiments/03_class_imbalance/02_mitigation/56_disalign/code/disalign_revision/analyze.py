"""Paired bootstrap of the revised DisAlign against exp-49's CE, balanced sampling and DisAlign.

exp-49's records are re-selected with its own validation-only rule and must reproduce its D, R
and G within 0.01 pp before any contrast is computed. Design, intervals and the material rule
(point >= 1 pp, lower bound > 0) are exp-49's.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import write_json

from analyze.paths import shard_keys

from efficient_lora.readout.reference import BA_TOLERANCE_PP
from efficient_lora.report.confirm import _distributions

from gcl_bracs.analyze import Dirs, _block, alignment
from gcl_bracs.records import read_json

from intended.analyze import _interval, _selected_dirs, _specs, share_summary, summarize

from disalign_revision import (
    BALANCED_GAMMA,
    EXP49_ANALYSIS,
    GRIDS,
    REPORT_DIR,
    Fit,
    intended_config,
    record_dir,
)
from disalign_revision.records import passed_reproduction
from disalign_revision.report import render
from disalign_revision.selection import load_lock, selected_gamma

__all__ = ["check_references", "contrasts", "run_analyze", "study_dirs", "write_tables"]

_EXP49_LABELS = {
    "ce:r1": "ce:r1",
    "ce:r100": "ce:r100",
    "bs:r100": "bs:r100",
    "disalign:r1": "original:r1",
    "disalign:r100": "original:r100",
}
_METHODS = ("original", *GRIDS)
_PAIRS = {
    "ablation_minus_original": ("ablation", "original"),
    "revised_minus_ablation": ("revised", "ablation"),
    "revised_minus_original": ("revised", "original"),
    "revised_minus_bs": ("revised", "bs"),
    "original_minus_bs": ("original", "bs"),
}


def study_dirs(config: dict[str, Any], lock: dict[str, Any]) -> Dirs:
    """Own record per label and shard; both grids share the balanced control."""
    dirs: Dirs = {}
    for grid in GRIDS:
        dirs[f"{grid}:r1"] = {
            (s, d): record_dir(config, Fit(s, d, "r1", BALANCED_GAMMA))
            for s, d in shard_keys()
        }
        chosen = {shard: selected_gamma(lock, grid, shard) for shard in shard_keys()}
        dirs[f"{grid}:r100"] = {
            (s, d): record_dir(config, Fit(s, d, "r100", gamma))
            for (s, d), gamma in chosen.items()
        }
    return dirs


def _reference_dirs(config: dict[str, Any]) -> tuple[dict[str, int], Dirs]:
    specs = _specs(intended_config(config))
    selections, dirs = _selected_dirs({label: specs[label] for label in _EXP49_LABELS})
    counts = Counter(selections["disalign:r100"].values())
    frequency = {f"{gamma:g}": counts[gamma] for gamma in GRIDS["ablation"]}
    return frequency, {_EXP49_LABELS[label]: by for label, by in dirs.items()}


def check_references(
    dists: dict[str, np.ndarray], published: dict[str, Any]
) -> dict[str, float]:
    """exp-49's D and the R and G of BS and original DisAlign, reproduced within 0.01 pp."""
    methods = published["methods"]
    original = _block(dists, "original")
    found = {
        "D": (dists["ce:r1"][0] - dists["ce:r100"][0], published["baseline"]["D"]),
        "R_bs": (dists["bs:r100"][0] - dists["ce:r100"][0], methods["bs"]["R"]),
        "R_original": (original["R"]["point"], methods["disalign"]["R"]),
        "G_original": (original["G"]["point"], methods["disalign"]["G"]),
    }
    for key, (value, expected) in found.items():
        if not abs(value - expected["point"]) <= BA_TOLERANCE_PP:
            raise ValueError(f"{key} = {value} does not reproduce {expected['point']}")
    return {key: float(value) for key, (value, _) in found.items()}


def contrasts(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    """D, recovery blocks, paired differences at ratio 100 and the remaining share of the deficit."""
    d = dists["ce:r1"] - dists["ce:r100"]
    r_bs = dists["bs:r100"] - dists["ce:r100"]
    paired = {
        name: dists[f"{a}:r100"] - dists[f"{b}:r100"] for name, (a, b) in _PAIRS.items()
    }
    remaining = paired["revised_minus_bs"] / paired["original_minus_bs"]
    return {
        "D": summarize(d),
        "bs": {"R": summarize(r_bs), "share": share_summary(r_bs / d)},
        "methods": {m: _block(dists, m) for m in _METHODS},
        "paired": {name: summarize(value) for name, value in paired.items()},
        "balanced_revised_minus_original": summarize(
            dists["revised:r1"] - dists["original:r1"]
        ),
        "remaining_deficit_share": _interval(remaining),
    }


def _frequency(lock: dict[str, Any], grid: str) -> dict[str, int]:
    counts = Counter(selected_gamma(lock, grid, shard) for shard in shard_keys())
    return {f"{gamma:g}": counts[gamma] for gamma in GRIDS[grid]}


def _analyze_dataset(config: dict[str, Any], report_dir: Path) -> dict[str, Any]:
    lock = load_lock(config, report_dir)
    frequency, dirs = _reference_dirs(config)
    dirs.update(study_dirs(config, lock))
    aligned = alignment(dirs)
    dists, extra = _distributions(config, dirs)
    published = read_json(EXP49_ANALYSIS)["datasets"][config["dataset"]["name"]]
    return {
        "exp49_reproduced": check_references(dists, published),
        "alignment": aligned,
        "replicates": extra["replicates"],
        "ba": {label: _interval(value) for label, value in dists.items()},
        **contrasts(dists),
        "thirds": extra["thirds"],
        "selection_frequency": {
            "original": frequency,
            **{grid: _frequency(lock, grid) for grid in GRIDS},
        },
    }


def run_analyze(configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` and ``results.tex`` for both datasets after a passed gate."""
    gate = passed_reproduction(configs, report_dir)
    analysis = {
        "reproduction": gate,
        "datasets": {
            c["dataset"]["name"]: _analyze_dataset(c, report_dir) for c in configs
        },
    }
    write_json(report_dir / "analysis.json", analysis)
    return write_tables(report_dir)


def write_tables(report_dir: Path = REPORT_DIR) -> Path:
    """Render ``results.tex`` from the stored ``analysis.json``."""
    path = report_dir / "results.tex"
    analysis = read_json(report_dir / "analysis.json")
    path.write_text(render(analysis), encoding="utf-8", newline="\n")
    return path

"""Contrasts on known values, validation-only selection and the consistency of the fits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from analyze.paths import run_dir, shard_keys

from intended import lr_paths
from intended.fit_lr import LAMBDA_NAME

from ldam_readout import CONTROL, METHOD, PROTOCOL
from ldam_readout.analyze import control_contrasts, fit_summary, run_analyze
from ldam_readout.report import render

from oko_readout import intended_config
from oko_readout.analyze import _study_dirs, contrasts, quality_summary

from intended_world import make_config, write_record

VALUES = {
    "ce:r1": 42.0,
    "ce:r100": 33.0,
    "bs:r100": 38.0,
    "ldam_drw:r1": 41.0,
    "ldam_drw:r100": 37.0,
    "cosine_ce:r1": 40.0,
    "cosine_ce:r100": 31.0,
}


def test_contrasts_on_known_values() -> None:
    shared = np.linspace(-3, 3, 11)
    dists = {label: value + shared for label, value in VALUES.items()}
    out = contrasts(dists, METHOD)
    points = {name: block["point"] for name, block in out[METHOD].items()}
    expected = {"R": 4, "share": 4 / 9, "G": -1, "R_minus_G": 5, "specific_share": 5 / 9}
    assert points == pytest.approx(expected)
    assert out["paired"]["ldam_drw_minus_bs"]["point"] == pytest.approx(-1)
    control = control_contrasts(dists)
    found = {name: row["point"] for name, row in control.items()}
    assert found == pytest.approx(
        {"loss:r1": 1, "loss:r100": 6, "head:r1": -2, "head:r100": -2}
    )
    assert control["loss:r100"]["verdict"] == "material"
    assert control["head:r100"]["lower"] == pytest.approx(-2)


def test_quality_differences_use_the_requested_method() -> None:
    values = {"ce:r100": 1.0, "bs:r100": 0.95, "ldam_drw:r100": 0.9}
    quality = {k: {"nll_ts": np.full(11, v)} for k, v in values.items()}
    out = quality_summary(quality, METHOD)
    assert out["ldam_drw_minus_ce"]["nll_ts"]["point"] == pytest.approx(-0.1)
    assert out["nll_ts_verdict"]["decision"] == "method_better"


def test_records_are_selected_by_validation_accuracy(tmp_path: Path) -> None:
    config = make_config(tmp_path, "bracs")
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "exp59")}
    own, exp49 = lr_paths(config), lr_paths(intended_config(config))
    candidates = [(own, a, METHOD, m) for a in ("r1", "r100") for m in (0.1, 0.5)]
    candidates += [(own, a, CONTROL, None) for a in ("r1", "r100")]
    candidates += [(exp49, a, "ce", None) for a in ("r1", "r100")]
    candidates += [(exp49, "r100", "bs", s) for s in (0.5, 1.0)]
    rows = np.zeros(2, dtype=int)
    for paths, arm, method, param in candidates:
        for split, draw in shard_keys():
            directory = run_dir(paths[split], arm, method, param, draw)
            best = param == 0.5
            scores = (0.6, 0.1) if best else (0.5, 0.9)
            write_record(directory, rows, rows, *scores)
    dirs = _study_dirs(config, {METHOD: [0.1, 0.5], CONTROL: [None]})
    assert set(dirs) == set(VALUES)
    assert dirs["ldam_drw:r100"][1, 4] == run_dir(own[1], "r100", METHOD, 0.5, 4)
    assert dirs["cosine_ce:r1"][2, 9] == run_dir(own[2], "r1", CONTROL, None, 9)


def _fits(root: Path, start: float) -> dict[tuple[int, int], Path]:
    dirs = {}
    for split, draw in shard_keys():
        directory = root / f"{start}" / f"{split}_{draw}"
        directory.mkdir(parents=True)
        lr = 0.03 if draw == 0 else 0.001
        row = {"max_m": 0.3, "selected_lr": lr, "start": start}
        (directory / LAMBDA_NAME).write_text(json.dumps(row), encoding="utf-8")
        dirs[split, draw] = directory
    return dirs


def test_fit_summary_counts_edges_and_refuses_another_start(tmp_path: Path) -> None:
    own, control = _fits(tmp_path, 0.6), _fits(tmp_path, 1.0)
    dirs = {f"{METHOD}:{a}": own for a in ("r1", "r100")}
    dirs |= {f"{CONTROL}:{a}": control for a in ("r1", "r100")}
    found = fit_summary(dirs, PROTOCOL, 0.6)
    lr = {"counts": {"0.03": 3, "0.001": 27}, "edge_hits": 3}
    assert found["cosine_ce:r1"] == {"lr": lr}
    max_m = {"counts": {"0.3": 30}, "edge_hits": 0}
    assert found["ldam_drw:r100"] == {"lr": lr, "max_m": max_m}
    with pytest.raises(ValueError, match="start"):
        fit_summary(dirs, PROTOCOL, 0.8)


def test_analysis_needs_both_datasets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both datasets"):
        run_analyze([{"dataset": {"name": "bracs"}}], tmp_path)


def _dataset() -> dict:
    dists = {label: np.full(11, value) for label, value in VALUES.items()}
    interval = {"point": 1.0, "lower": 0.5, "upper": 1.5}
    metrics = dict.fromkeys(("nll", "nll_ts", "ece", "ece_ts"), interval)
    levels = {f"{m}:r100": metrics for m in ("ce", "bs", METHOD)}
    counts = {"lr": {"counts": {"0.0003": 30}}, "max_m": {"counts": {"0.3": 30}}}
    scores = {f"start{s}_x1": [[50.0], [51.0], [52.0]] for s in ("0", "0.4", "0.6")}
    scores |= {f"start{s}_x1": [[50.0]] * 3 for s in ("0.8", "1")}
    scores |= {f"start{s}_x4": [[53.0]] * 3 for s in ("0.4", "0.6", "0.8")}
    return {
        **contrasts(dists, METHOD),
        "control": control_contrasts(dists),
        "ba": dict.fromkeys(VALUES, interval),
        "thirds": dict.fromkeys(VALUES, {"head": 50.0, "body": 40.0, "tail": 30.0}),
        "quality": {"levels": levels, f"{METHOD}_minus_ce": metrics},
        "fits": {f"{METHOD}:{a}": counts for a in ("r1", "r100")},
        "screen": {"validation_ba": scores},
    }


def test_render_writes_the_stored_numbers() -> None:
    text = render({"datasets": {"bracs": _dataset(), "tcga_ut": _dataset()}})
    assert text.count("\\newcommand") == 7
    assert "LDAM-DRW $-$ balanced sampling & -- & $-$1.00 [$-$1.00, $-$1.00]" in text
    assert "$\\rho=100$ & 0 & 0 & 0 & 30 & 0 & 0 & 0 & 0 & 0 & 30 & 0" in text
    assert "\\multicolumn{7}{c}{Largest margin $m$}" in text
    assert "$1\\times$ & 51.00 & 51.00 & 51.00 & 50.00 & 50.00" in text
    assert "$4\\times$ & -- & 53.00 & 53.00 & 53.00 & --" in text

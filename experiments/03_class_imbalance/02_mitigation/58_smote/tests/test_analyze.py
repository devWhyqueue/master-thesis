"""Paired contrasts, validation-only selection, fit summary and the generated tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from analyze.paths import run_dir, shard_keys

from intended import lr_paths
from intended.fit_lr import LAMBDA_NAME

from oko_readout import intended_config

from smote_readout.analyze import (
    _study_dirs,
    contrasts,
    fit_summary,
    quality_summary,
    run_analyze,
)
from smote_readout.report import render

from intended_world import make_config, write_record

VALUES = {"ce:r1": 42.0, "ce:r100": 33.0, "bs:r100": 38.0, "smote:r100": 37.0}
METRICS = ("nll", "ece", "nll_ts", "ece_ts")


def _dists() -> dict[str, np.ndarray]:
    return {k: np.full(11, v) for k, v in VALUES.items()}


def test_contrasts_are_paired_per_replicate() -> None:
    shared = np.linspace(-3, 3, 11)
    out = contrasts({k: v + shared for k, v in _dists().items()})
    found = {
        "R": out["smote"]["R"],
        "share": out["smote"]["share"],
        "R_bs": out["bs"]["R"],
        "difference": out["smote_minus_bs"],
    }
    expected = {"R": 4.0, "share": 4 / 9, "R_bs": 5.0, "difference": -1.0}
    for name, value in expected.items():
        interval = [found[name][key] for key in ("point", "lower", "upper")]
        assert interval == pytest.approx([value] * 3)
    assert out["smote"]["R"]["verdict"] == "material"


def test_study_dirs_follow_validation_and_break_ties_to_the_smaller_k(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, "bracs")
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "exp58")}
    config["smote"] = {"neighbours": [1, 3, 5]}
    own, exp49 = lr_paths(config), lr_paths(intended_config(config))
    candidates = [(own, "r100", "smote", k) for k in (1, 3, 5)]
    candidates += [(exp49, arm, "ce", None) for arm in ("r1", "r100")]
    candidates += [(exp49, "r100", "bs", s) for s in (0.5, 1.0)]
    rows = np.zeros(2, dtype=int)
    for paths, arm, method, param in candidates:
        scores = (0.6, 0.1) if param in (3, 5, 0.5) else (0.5, 0.9)
        for split, draw in shard_keys():
            directory = run_dir(paths[split], arm, method, param, draw)
            write_record(directory, rows, rows, *scores)
    dirs = _study_dirs(config)
    assert set(dirs) == set(VALUES)
    assert dirs["smote:r100"][(1, 4)] == run_dir(own[1], "r100", "smote", 3, 4)
    assert dirs["bs:r100"][(0, 0)] == run_dir(exp49[0], "r100", "bs", 0.5, 0)


def _quality() -> dict[str, dict[str, np.ndarray]]:
    values = {"ce:r100": 1.0, "bs:r100": 0.95, "smote:r100": 0.9}
    return {k: {m: np.full(11, v) for m in METRICS} for k, v in values.items()}


def test_scaled_nll_uses_the_exp46_margin() -> None:
    out = quality_summary(_quality())
    assert out["nll_ts_verdict"]["estimate"] == pytest.approx(-0.1)
    assert out["nll_ts_verdict"]["decision"] == "method_better"
    assert out["smote_minus_ce"]["ece"]["point"] == pytest.approx(-0.1)
    assert out["levels"]["bs:r100"]["ece"]["point"] == pytest.approx(0.95)


def _write_fits(root: Path, selected: int) -> dict[tuple[int, int], Path]:
    row = {
        "selected_index": selected,
        "selected_lambda": 0.01,
        "k": 5,
        "converged": [True, False],
    }
    dirs = {}
    for split, draw in shard_keys():
        directory = root / f"{split}_{draw}"
        directory.mkdir(parents=True)
        (directory / LAMBDA_NAME).write_text(json.dumps(row), encoding="utf-8")
        dirs[(split, draw)] = directory
    return dirs


def test_fit_summary_counts_choices_and_refuses_unconverged_winners(
    tmp_path: Path,
) -> None:
    expected = {"k": {"5": 30}, "lambda": {"0.01": 30}, "unconverged": 30}
    assert fit_summary(_write_fits(tmp_path / "good", 0)) == expected
    with pytest.raises(ValueError, match="converge"):
        fit_summary(_write_fits(tmp_path / "bad", 1))


def test_analysis_needs_both_datasets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both datasets"):
        run_analyze([make_config(tmp_path, "bracs")], tmp_path)


def _dataset() -> dict:
    data = contrasts(_dists())
    data["ba"] = {
        k: {"point": v, "lower": v - 1, "upper": v + 1} for k, v in VALUES.items()
    }
    third = {"head": 50.0, "body": 40.0, "tail": 30.0}
    data["thirds"] = {k: third for k in VALUES}
    data["quality"] = quality_summary(_quality())
    data["fits"] = {"k": {"5": 30}, "lambda": {"0.01": 30}, "unconverged": 0}
    return data


def test_render_writes_every_table_for_both_datasets() -> None:
    text = render({"datasets": {"bracs": _dataset(), "tcga_ut": _dataset()}})
    names = ("BA", "Recovery", "Paired", "Thirds", "Quality", "Neighbours", "Penalties")
    for name in names:
        assert f"{{\\Table{name}}}" in text
    assert text.count("\\emph{BRACS}") == text.count("\\emph{TCGA-UT}") == len(names)
    assert "SMOTE $-$ balanced sampling & $-$1.00 [$-$1.00, $-$1.00]" in text
    assert "Draws & 0 & 0 & 30 & 0" in text
    assert "$10^{-6}$ & $10^{-5}$" in text

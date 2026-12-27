"""Paired contrasts, exp-49 reproduction, set-count consistency and the generated tables."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from imbalance_benchmark.common import write_run_record

from analyze.paths import run_dir, shard_keys

from gcl_bracs.analyze import alignment

from intended import lr_paths
from intended.fit_lr import LAMBDA_NAME

from oko_readout import intended_config
from oko_readout.analyze import (
    _study_dirs,
    check_references,
    contrasts,
    fit_summary,
    quality_summary,
)
from oko_readout.report import render

from intended_world import make_config, write_record

VALUES = {
    "ce:r1": 42.0,
    "ce:r100": 33.0,
    "bs:r100": 38.0,
    "oko:r1": 41.0,
    "oko:r100": 37.0,
}
PUBLISHED = {
    "baseline": {"D": {"point": 9.0}},
    "methods": {"bs": {"R": {"point": 5.0}}},
}
METRICS = ("nll", "ece", "nll_ts", "ece_ts")


def _dists() -> dict[str, np.ndarray]:
    return {k: np.full(11, v) for k, v in VALUES.items()}


def test_contrasts_are_paired_per_replicate() -> None:
    shared = np.linspace(-3, 3, 11)
    out = contrasts({k: v + shared for k, v in _dists().items()})
    expected = {
        "R": 4.0,
        "share": 4 / 9,
        "G": -1.0,
        "R_minus_G": 5.0,
        "specific_share": 5 / 9,
    }
    for name, value in expected.items():
        found = [out["oko"][name][key] for key in ("point", "lower", "upper")]
        assert found == pytest.approx([value] * 3)
    assert out["oko"]["R"]["verdict"] == "material"
    assert out["paired"]["oko_minus_bs"]["point"] == pytest.approx(-1.0)
    assert out["paired"]["oko_minus_bs_specific"]["point"] == pytest.approx(0.0)


def test_references_must_match_the_published_values() -> None:
    assert check_references(_dists(), PUBLISHED)["R_bs"] == pytest.approx(5.0)
    for path in (("baseline", "D"), ("methods", "bs", "R")):
        changed = copy.deepcopy(PUBLISHED)
        node = changed
        for key in path:
            node = node[key]
        node["point"] += 0.02
        with pytest.raises(ValueError, match="does not reproduce"):
            check_references(_dists(), changed)


def _record(path: Path, counts: dict[str, int]) -> Path:
    test = {"labels": np.array([0, 1, 0]), "preds": np.zeros(3, dtype=int)}
    write_run_record(path, {"class_counts": counts, "splits": {"test": test}})
    return path


def test_differing_class_counts_are_refused(tmp_path: Path) -> None:
    good = _record(tmp_path / "good", {"a": 2, "b": 1})
    bad = _record(tmp_path / "bad", {"a": 1, "b": 2})
    dirs = {label: {k: good for k in shard_keys()} for label in ("ce:r100", "oko:r100")}
    assert alignment(dirs)["shards"] == 30
    dirs["oko:r100"][(2, 9)] = bad
    with pytest.raises(ValueError, match="oko:r100"):
        alignment(dirs)


def test_study_dirs_follow_validation_not_test_accuracy(tmp_path: Path) -> None:
    config = make_config(tmp_path, "bracs")
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "exp57")}
    config["oko"] = {"odd_counts": [1, 2]}
    own, exp49 = lr_paths(config), lr_paths(intended_config(config))
    candidates = [(own, arm, "oko", k) for arm in ("r1", "r100") for k in (1, 2)]
    candidates += [(exp49, arm, "ce", None) for arm in ("r1", "r100")]
    candidates += [(exp49, "r100", "bs", s) for s in (0.5, 1.0)]
    rows = np.zeros(2, dtype=int)
    for paths, arm, method, param in candidates:
        for split, draw in shard_keys():
            directory = run_dir(paths[split], arm, method, param, draw)
            best = param in (2, 0.5)
            write_record(directory, rows, rows, 0.6 if best else 0.5, 0.1 if best else 0.9)
    dirs = _study_dirs(config)
    assert set(dirs) == set(VALUES)
    assert dirs["oko:r100"][(1, 4)] == run_dir(own[1], "r100", "oko", 2, 4)
    assert dirs["oko:r1"][(2, 9)] == run_dir(own[2], "r1", "oko", 2, 9)
    assert dirs["bs:r100"][(0, 0)] == run_dir(exp49[0], "r100", "bs", 0.5, 0)


def _quality() -> dict[str, dict[str, np.ndarray]]:
    values = {"ce:r100": 1.0, "bs:r100": 0.95, "oko:r100": 0.9}
    return {k: {m: np.full(11, v) for m in METRICS} for k, v in values.items()}


def test_scaled_nll_uses_the_exp46_margin() -> None:
    out = quality_summary(_quality())
    assert out["nll_ts_verdict"]["estimate"] == pytest.approx(-0.1)
    assert out["nll_ts_verdict"]["decision"] == "method_better"
    assert out["oko_minus_ce"]["ece"]["point"] == pytest.approx(-0.1)
    assert out["levels"]["bs:r100"]["ece"]["point"] == pytest.approx(0.95)


def _write_fits(
    root: Path, multiplier: int, selected: int = 0
) -> dict[tuple[int, int], Path]:
    row = {
        "selected_index": selected,
        "selected_lambda": 0.01,
        "multiplier": multiplier,
        "k": 4,
        "converged": [True, False],
    }
    dirs = {}
    for split, draw in shard_keys():
        directory = root / f"{split}_{draw}"
        directory.mkdir()
        (directory / LAMBDA_NAME).write_text(json.dumps(row), encoding="utf-8")
        dirs[(split, draw)] = directory
    return dirs


def test_fit_summary_counts_choices_and_refuses_another_set_count(
    tmp_path: Path,
) -> None:
    fits = _write_fits(tmp_path, 2)
    dirs = {"oko:r1": fits, "oko:r100": fits}
    expected = {"k": {"4": 30}, "lambda": {"0.01": 30}, "unconverged": 30}
    assert fit_summary(dirs, 2) == {"r1": expected, "r100": expected}
    with pytest.raises(ValueError, match="set count"):
        fit_summary(dirs, 1)


def test_fit_summary_refuses_an_unconverged_selected_fit(tmp_path: Path) -> None:
    fits = _write_fits(tmp_path, 2, selected=1)
    with pytest.raises(ValueError, match="did not converge"):
        fit_summary({"oko:r1": fits, "oko:r100": fits}, 2)


def _dataset() -> dict:
    data = contrasts(_dists())
    data["ba"] = {
        k: {"point": v, "lower": v - 1, "upper": v + 1} for k, v in VALUES.items()
    }
    third = {"head": 50.0, "body": 40.0, "tail": 30.0}
    data["thirds"] = {k: third for k in VALUES}
    data["quality"] = quality_summary(_quality())
    chosen = {"k": {"4": 30}, "lambda": {"0.01": 30}, "unconverged": 0}
    data["fits"] = {"r1": chosen, "r100": chosen}
    scores = {"1": {"1": 50.0, "2": 50.1, "4": 50.2}}
    data["set_count"] = {"multiplier": 1, "validation_ba": scores}
    return data


def test_render_writes_every_table_for_both_datasets() -> None:
    text = render({"datasets": {"bracs": _dataset(), "tcga_ut": _dataset()}})
    names = (
        "BA",
        "Recovery",
        "Paired",
        "Thirds",
        "Quality",
        "OddCounts",
        "Penalties",
        "SetCount",
    )
    for name in names:
        assert f"{{\\Table{name}}}" in text
        assert text.count("\\emph{BRACS}") == len(names)
    assert "OKO $-$ balanced sampling & -1.00 [-1.00, -1.00]" in text
    assert "$\\rho=100$ & 0 & 0 & 30 & 0 & --" in text
    assert "$\\rho=100$ & 0 & 0 & 30 & -- & 0" in text
    assert "$10^{-6}$ & $10^{-5}$" in text
    assert "1 & 50.00 & 50.10 & 50.20 & --" in text

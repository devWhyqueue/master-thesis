"""Protocol, screen, lock, main fits, resume and the CLI on exp-49's synthetic world."""

from __future__ import annotations

import copy
import json
import runpy
from itertools import product

import numpy as np
import pytest
import yaml
from imbalance_benchmark.common import (
    EVAL_ARRAYS_NAME,
    REPO_ROOT,
    RUN_RECORD_NAME,
    read_run_record,
)

import ldam_readout
from analyze.paths import run_dir

from intended import lr_paths
from intended.fit_lr import LAMBDA_NAME, fit_lr_shard

from ldam_readout import PROTOCOL, fit, load_study_config, screen
from ldam_readout.fit import fit_shard
from ldam_readout.screen import (
    budget_gain,
    choose_start,
    load_lock,
    lock_start,
    run_screen,
)

from oko_readout import intended_config

from intended_world import build_world, patch_freeze_loader, write_damage_records

SCREENED = {**PROTOCOL, "screen": {**PROTOCOL["screen"], "draws": [0]}}
STUDY = REPO_ROOT / "experiments/03_class_imbalance/02_mitigation/59_ldam_drw"


@pytest.fixture
def world(tmp_path, monkeypatch) -> dict:
    patch_freeze_loader(monkeypatch)
    exp49 = build_world(tmp_path)
    exp49["mitigation"]["train"]["stage1"]["steps"] = 10
    write_damage_records(exp49, [(0, 0)])
    fit_lr_shard(exp49, 0, 0, "ce")
    config = copy.deepcopy(exp49)
    config["intended_outputs"] = exp49["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "exp59")}
    config["ldam"] = {**copy.deepcopy(SCREENED), "max_m": [0.1, 0.5], "lr": [0.001, 0.01]}
    return config


@pytest.mark.parametrize(("dataset", "steps"), [("bracs", 600), ("tcga_ut", 2400)])
def test_study_config_keeps_the_exp49_recipe(dataset: str, steps: int) -> None:
    config = load_study_config(STUDY / f"configs/{dataset}.yaml")
    assert config["mitigation"]["train"]["stage1"]["steps"] == steps
    draws = {"bracs": [0, 1, 2], "tcga_ut": [0]}[dataset]
    assert config["ldam"]["screen"]["draws"] == draws
    assert f"59_ldam_drw/outputs/{dataset}" in config["paths"]["outputs"]
    assert f"49_intended_mitigation/outputs/{dataset}" in config["intended_outputs"]


def test_changed_protocol_is_rejected(tmp_path) -> None:
    own = yaml.safe_load((STUDY / "configs/bracs.yaml").read_text(encoding="utf-8"))
    own["protocol"]["max_m"] = [0.5]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(own), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        load_study_config(path)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({0.4: 50.0, 0.6: 50.0, 0.8: 49.75}, 0.8),
        ({0.4: 50.0, 0.6: 49.8, 0.8: 49.7}, 0.6),
        ({0.4: 50.0, 0.6: 49.0, 0.8: 49.0}, 0.4),
        ({0.4: 50.0, 0.6: 49.0, 0.8: 49.9}, 0.8),
    ],
)
def test_latest_start_close_to_the_best_is_chosen(scores, expected) -> None:
    assert choose_start(scores, 0.25) == expected


def test_budget_gain_counts_positive_splits() -> None:
    found = budget_gain([50.0, 50.0, 50.0], [54.0, 49.0, 50.0])
    assert found == {"mean_gain_pp": 1.0, "positive_splits": 1}


def _write_screen(config: dict, longer: list[float]) -> None:
    for start, factor in screen._candidates(config):
        for split, draw in product(range(3), config["ldam"]["screen"]["draws"]):
            path = screen._path(config, (split, draw), start, factor)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Start 0 is best but only described, so it must not influence the lock.
            score = 50.0 + draw + longer[split] * (factor > 1) + 9 * (start == 0)
            path.write_text(json.dumps({"validation_ba": score}), encoding="utf-8")


@pytest.mark.parametrize(
    ("longer", "stops"),
    [([1.0, 1.0, 1.0], True), ([2.0, 1.0, 0.0], True), ([3.0, 0.0, 0.0], False), ([0.9] * 3, False)],
)
def test_lock_stops_without_a_file_if_longer_training_helps(
    tmp_path, longer, stops
) -> None:
    config = {
        "dataset": {"name": "bracs"},
        "paths": {"outputs": str(tmp_path / "out")},
        "ldam": copy.deepcopy(SCREENED),
    }
    config["ldam"]["screen"]["draws"] = [0, 1, 2]
    _write_screen(config, longer)
    if stops:
        with pytest.raises(ValueError, match="longer training"):
            lock_start(config, tmp_path)
        assert not list(tmp_path.glob("start_*.json"))
    else:
        lock_start(config, tmp_path)
        lock = load_lock(config, tmp_path)
        assert lock["start"] == 0.8
        assert lock["validation_ba"]["start0.8_x1"] == [[50.0, 51.0, 52.0]] * 3


def test_lock_of_other_scores_or_protocol_is_refused(tmp_path) -> None:
    config = {
        "dataset": {"name": "bracs"},
        "paths": {"outputs": str(tmp_path / "out")},
        "ldam": copy.deepcopy(SCREENED),
    }
    with pytest.raises(ValueError, match="lock"):
        load_lock(config, tmp_path)
    with pytest.raises(ValueError, match="missing"):
        lock_start(config, tmp_path)
    _write_screen(config, [0.0] * 3)
    path = lock_start(config, tmp_path)
    assert lock_start(config, tmp_path) == path
    with pytest.raises(ValueError, match="lock"):
        load_lock({**config, "ldam": {**SCREENED, "id": "other"}}, tmp_path)
    _write_screen(config, [0.5] * 3)
    with pytest.raises(ValueError, match="differs"):
        lock_start(config, tmp_path)


def test_screen_fits_the_full_grid_on_validation_only(world: dict, tmp_path) -> None:
    with pytest.raises(ValueError, match="draw 1"):
        run_screen(world, 0, 1)
    assert run_screen(world, 0, 0) == 8
    assert run_screen(world, 0, 0) == 0
    written = [p for p in (tmp_path / "exp59").rglob("*") if p.is_file()]
    assert len(written) == 8
    assert not any("test" in p.read_text(encoding="utf-8") for p in written)
    row = json.loads(screen._path(world, (0, 0), 0.4, 4).read_text(encoding="utf-8"))
    assert row["steps"] == 40
    scores = [s for c in row["candidates"] for s in c["val_scores"]]
    assert len(scores) == 4 and row["validation_ba"] == max(scores)


def test_main_fits_record_every_candidate_and_resume(world: dict, monkeypatch) -> None:
    monkeypatch.setattr(fit, "load_lock", lambda *_: {"start": 0.6})
    assert fit_shard(world, 0, 0) == 6
    assert fit_shard(world, 0, 0) == 0
    paths = lr_paths(world)[0]
    reference = run_dir(lr_paths(intended_config(world))[0], "r100", "ce", None, 0)
    directory = run_dir(paths, "r100", "ldam_drw", 0.5, 0)
    record, ce = read_run_record(directory), read_run_record(reference)
    assert record is not None and ce is not None
    assert record["class_counts"] == ce["class_counts"]
    stored = record["splits"]["test"]["logits"]
    assert np.abs(stored).max() <= 30 + 1e-4
    selection = json.loads((directory / LAMBDA_NAME).read_text(encoding="utf-8"))
    assert (selection["max_m"], selection["start"]) == (0.5, 0.6)
    validation = record["splits"]["validation"]["endpoints"]
    expected = 100 * validation["patient_macro_balanced_accuracy"]
    assert selection["validation_ba"] == pytest.approx(expected)
    control = run_dir(paths, "r100", "cosine_ce", None, 0) / LAMBDA_NAME
    control_knobs = json.loads(control.read_text(encoding="utf-8"))
    assert (control_knobs["max_m"], control_knobs["start"]) == (0.0, 1.0)
    (directory / RUN_RECORD_NAME).unlink()
    assert fit_shard(world, 0, 0) == 1
    again = read_run_record(directory)
    assert again is not None
    np.testing.assert_array_equal(again["splits"]["test"]["logits"], stored)


def test_rows_that_differ_from_the_ce_record_stop_the_fit(
    world: dict, monkeypatch
) -> None:
    monkeypatch.setattr(fit, "load_lock", lambda *_: {"start": 0.6})
    directory = run_dir(lr_paths(intended_config(world))[0], "r1", "ce", None, 0)
    with np.load(directory / EVAL_ARRAYS_NAME) as arrays:
        corrupted = {k: arrays[k].copy() for k in arrays.files}
    corrupted["test_labels"][:] = corrupted["test_labels"][::-1].copy()
    np.savez_compressed(directory / EVAL_ARRAYS_NAME, **corrupted)
    with pytest.raises(ValueError, match="CE record"):
        fit_shard(world, 0, 0)


def test_cli_runs_screen_lock_and_fit(world: dict, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ldam_readout, "load_study_config", lambda _: world)
    monkeypatch.setattr(screen, "N_SPLITS", 1)
    for function in (screen.lock_start, screen.load_lock):
        monkeypatch.setattr(function, "__defaults__", (tmp_path,))
    # A 10-step toy run is always under-trained; the budget rule has its own test.
    world["ldam"]["screen"]["budget_gain_pp"] = 100.0
    main = runpy.run_path(str(STUDY / "code/__main__.py"))["main"]
    config = ["--config", "unused"]
    main([*config, "screen", "--split", "0", "--draw", "0"])
    main([*config, "lock"])
    assert (tmp_path / "start_bracs.json").is_file()
    main([*config, "fit", "--split", "0", "--draw", "0"])
    assert len(list((tmp_path / "exp59").rglob(RUN_RECORD_NAME))) == 6

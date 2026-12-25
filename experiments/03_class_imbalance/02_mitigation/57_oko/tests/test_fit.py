"""Protocol, set-count screen, lock, main fits and resume on exp-49's synthetic world."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import yaml
from imbalance_benchmark.common import (
    EVAL_ARRAYS_NAME,
    REPO_ROOT,
    RUN_RECORD_NAME,
    read_run_record,
)

from analyze.paths import run_dir

from intended import lr_paths
from intended.fit_lr import LAMBDA_NAME, fit_lr_shard

from oko_readout import fit, intended_config, load_study_config, screen
from oko_readout.fit import fit_shard
from oko_readout.screen import (
    choose_multiplier,
    load_lock,
    lock_multiplier,
    run_screen,
)

from intended_world import build_world, patch_freeze_loader, write_damage_records

CONFIGS = REPO_ROOT / "experiments/03_class_imbalance/02_mitigation/57_oko/configs"
SCREENS = {
    "bracs": {"draws": [0, 1, 2], "multipliers": [1, 2, 4, 8], "tolerance_pp": 0.25},
    "tcga_ut": {"draws": [0], "multipliers": [1, 2, 4], "tolerance_pp": 0.25},
}
FLAT = {1: 50.0, 2: 50.0, 4: 50.0}


@pytest.fixture
def world(tmp_path, monkeypatch) -> dict:
    patch_freeze_loader(monkeypatch)
    exp49 = build_world(tmp_path)
    write_damage_records(exp49, [(0, 0)])
    fit_lr_shard(exp49, 0, 0, "ce")
    config = copy.deepcopy(exp49)
    config["intended_outputs"] = exp49["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "exp57")}
    config["oko"] = {
        "id": "synthetic",
        "odd_counts": [1, 2],
        "screen": {"draws": [0], "multipliers": [1, 2, 4], "tolerance_pp": 0.25},
    }
    return config


@pytest.mark.parametrize(
    ("dataset", "grid"), [("bracs", [1, 2, 4, 6]), ("tcga_ut", [1, 2, 4, 8])]
)
def test_study_config_keeps_the_exp49_design(dataset: str, grid: list[int]) -> None:
    config = load_study_config(CONFIGS / f"{dataset}.yaml")
    assert config["oko"]["odd_counts"] == grid
    assert config["oko"]["screen"] == SCREENS[dataset]
    assert "57_oko" in config["paths"]["outputs"]
    assert "49_intended" in intended_config(config)["paths"]["outputs"]


def test_changed_protocol_is_rejected(tmp_path) -> None:
    own = yaml.safe_load((CONFIGS / "bracs.yaml").read_text(encoding="utf-8"))
    own["protocol"]["odd_counts"] = [1, 2, 4, 8]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(own), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        load_study_config(path)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (FLAT, FLAT, 1),
        ({1: 49.8, 2: 50.0, 4: 50.0}, {1: 51.0, 2: 50.0, 4: 50.0}, 1),
        (FLAT, {1: 49.7, 2: 49.8, 4: 50.0}, 2),
        (FLAT, {1: 49.0, 2: 49.7, 4: 50.0}, None),
        (FLAT, {1: 50.0, 2: 49.7, 4: 50.0}, None),
    ],
)
def test_smallest_sufficient_set_count_or_stop(low, high, expected) -> None:
    assert choose_multiplier({1: low, 6: high}, 0.25) == expected


def test_screen_reads_validation_only_and_locks_once(
    world: dict, tmp_path, monkeypatch
) -> None:
    with pytest.raises(ValueError, match="draw 1"):
        run_screen(world, 0, 1)
    assert run_screen(world, 0, 0) == 6
    assert run_screen(world, 0, 0) == 0
    written = [p for p in (tmp_path / "exp57").rglob("*") if p.is_file()]
    assert len(written) == 6
    assert not any("test" in p.read_text(encoding="utf-8") for p in written)
    with pytest.raises(ValueError, match="missing"):
        lock_multiplier(world, tmp_path)
    monkeypatch.setattr(screen, "N_SPLITS", 1)
    more = {**world, "oko": {**world["oko"], "screen": {**world["oko"]["screen"], "draws": [0, 1]}}}
    with pytest.raises(ValueError, match="draw=1"):
        lock_multiplier(more, tmp_path)
    path = lock_multiplier(world, tmp_path)
    assert lock_multiplier(world, tmp_path) == path
    locked = json.loads(path.read_text(encoding="utf-8"))
    assert len(locked["runs"]["2"]["4"]) == 1
    path.write_text(json.dumps({**locked, "multiplier": 3}), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        lock_multiplier(world, tmp_path)


def test_fits_need_a_passed_lock_of_this_protocol(tmp_path) -> None:
    config = {"dataset": {"name": "bracs"}, "oko": {"id": "synthetic"}}
    path = tmp_path / "set_count_bracs.json"
    with pytest.raises(ValueError, match="lock"):
        load_lock(config, tmp_path)
    for protocol, multiplier in ((config["oko"], None), ({"id": "other"}, 2)):
        lock = {"protocol": protocol, "multiplier": multiplier}
        path.write_text(json.dumps(lock), encoding="utf-8")
        with pytest.raises(ValueError, match="lock"):
            load_lock(config, tmp_path)
    path.write_text(json.dumps({"protocol": config["oko"], "multiplier": 2}))
    assert load_lock(config, tmp_path)["multiplier"] == 2


def test_main_fits_record_every_candidate_and_resume(world: dict, monkeypatch) -> None:
    monkeypatch.setattr(fit, "load_lock", lambda *_: {"multiplier": 2})
    assert fit_shard(world, 0, 0) == 4
    assert fit_shard(world, 0, 0) == 0
    reference = run_dir(lr_paths(intended_config(world))[0], "r100", "ce", None, 0)
    directory = run_dir(lr_paths(world)[0], "r100", "oko", 2, 0)
    record, ce = read_run_record(directory), read_run_record(reference)
    assert record is not None and ce is not None
    assert record["class_counts"] == ce["class_counts"]
    selection = json.loads((directory / LAMBDA_NAME).read_text(encoding="utf-8"))
    assert selection["converged"][selection["selected_index"]]
    assert (selection["k"], selection["multiplier"]) == (2, 2)
    assert selection["n_sets"] == 2 * sum(ce["class_counts"].values())
    (directory / RUN_RECORD_NAME).unlink()
    assert fit_shard(world, 0, 0) == 1
    again = read_run_record(directory)
    assert again is not None
    stored, refit = (r["splits"]["test"]["logits"] for r in (record, again))
    np.testing.assert_array_equal(refit, stored)


def test_rows_that_differ_from_the_ce_record_stop_the_fit(
    world: dict, monkeypatch
) -> None:
    monkeypatch.setattr(fit, "load_lock", lambda *_: {"multiplier": 1})
    directory = run_dir(lr_paths(intended_config(world))[0], "r1", "ce", None, 0)
    with np.load(directory / EVAL_ARRAYS_NAME) as arrays:
        corrupted = {k: arrays[k].copy() for k in arrays.files}
    corrupted["test_labels"][:] = corrupted["test_labels"][::-1].copy()
    np.savez_compressed(directory / EVAL_ARRAYS_NAME, **corrupted)
    with pytest.raises(ValueError, match="CE record"):
        fit_shard(world, 0, 0)

"""Fits, resume, validation gate and records on exp-49's synthetic world."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch
from imbalance_benchmark.common import EVAL_ARRAYS_NAME, read_run_record
from imbalance_benchmark.datasets.features import cache

from analyze.paths import run_dir, shard_keys
from analyze.select import _validation_ba

from intended import lr_paths
from intended.fit_lr import disalign_artifacts, disalign_logits, fit_lr_shard

from lora_ablation import init_seed

from mitigation.train.stage2 import disalign_eval_logits, fit_disalign

from disalign_revision import Fit, calibrators, inputs, intended_config, record_dir, records
from disalign_revision.calibrators import fit_split, read_audit
from disalign_revision.inputs import load_readout, load_split_data, score
from disalign_revision.records import check_reproduction, passed_reproduction, write_records

from intended_world import build_world, patch_freeze_loader, write_damage_records

ABLATION, REVISED = Fit(0, 0, "r100", 2.0), Fit(0, 0, "r100", 3.0)
BALANCED = Fit(0, 0, "r1", 1.0)


def _lock(mark: str = "mark") -> dict:
    keys = [f"{s}-{d}" for s, d in shard_keys()]
    chosen = {"ablation": 2.0, "revised": 3.0}
    selection = {
        grid: {k: {"gamma": gamma, "validation_ba": 50.0} for k in keys}
        for grid, gamma in chosen.items()
    }
    return {"fingerprint": mark, "selection": selection}


def _references(config: dict) -> pd.DataFrame:
    paths = lr_paths(intended_config(config))[0]

    def stored(method: str, param: float | None) -> float:
        return 100 * _validation_ba(run_dir(paths, "r100", method, param, 0))

    directory = run_dir(paths, "r100", "ce", None, 0)
    row = {"ce": stored("ce", None), "bs": stored("bs", 1.0)}
    row |= {gamma: stored("disalign", gamma) for gamma in (0.5, 1.0, 1.5, 2.0)}
    row["penalty"] = pd.read_json(directory / "lambda.json", typ="series")["selected_lambda"]
    index = pd.MultiIndex.from_tuples([(0, 0)], names=["split", "draw"])
    return pd.DataFrame([row], index=index)


@pytest.fixture
def world(tmp_path, monkeypatch) -> dict:
    patch_freeze_loader(monkeypatch)
    exp49 = build_world(tmp_path)
    write_damage_records(exp49, [(0, 0)])
    fit_lr_shard(exp49, 0, 0, "ce")
    fit_lr_shard(exp49, 0, 0, "rest")
    config = copy.deepcopy(exp49)
    config["intended_outputs"] = exp49["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "exp56")}
    config["mitigation"]["train"]["stage2"]["lr"] = 0.01
    reference = _references(config)
    monkeypatch.setattr(inputs, "references", lambda dataset: reference)
    monkeypatch.setattr(calibrators, "load_lock", lambda *_: _lock())
    return config


def test_split_extraction_keeps_the_legacy_calibration(world: dict) -> None:
    data = load_split_data(world, 0, with_test=True)
    readout = load_readout(data, REVISED)
    seed = init_seed(0, 0)
    legacy = disalign_logits(world, readout.arm, data.evals, readout.head, 3.0, seed)
    artifacts = disalign_artifacts(readout.arm, data.evals, readout.head)
    cpu = torch.device("cpu")
    fitted = fit_disalign(artifacts, 3.0, 3, world, cpu, seed)
    for found, expected in zip(disalign_eval_logits(artifacts, *fitted, cpu), legacy):
        np.testing.assert_array_equal(found, expected)


def test_legacy_records_are_reproduced_at_the_original_rate(world: dict) -> None:
    data = load_split_data(world, 0, with_test=True)
    readout = load_readout(data, ABLATION)
    exp49 = copy.deepcopy(world)
    exp49["mitigation"]["train"]["stage2"]["lr"] = 0.001
    _, test = disalign_logits(exp49, readout.arm, data.evals, readout.head, 2.0, init_seed(0, 0))
    directory = run_dir(lr_paths(intended_config(world))[0], "r100", "disalign", 2.0, 0)
    stored = read_run_record(directory, splits=("test",), array_fields=("logits",))
    np.testing.assert_allclose(stored["splits"]["test"]["logits"], test, atol=1e-9)


def test_fit_stage_withholds_test_data_and_resumes(world: dict, monkeypatch) -> None:
    assert len(load_split_data(world, 0).evals.test_y) == 0
    assert fit_split(world, 0, [0]) == 3
    assert not record_dir(world, REVISED).exists()
    monkeypatch.setattr(calibrators, "load_split_data", lambda *a: pytest.fail("refit"))
    assert fit_split(world, 0, [0]) == 0
    with pytest.raises(ValueError, match="another protocol"):
        read_audit(world, REVISED, "other")


def test_one_process_loads_both_datasets(world: dict, tmp_path, monkeypatch) -> None:
    second = tmp_path / "second"
    second.mkdir()
    first = load_split_data(world, 0, with_test=True)
    assert cache._BANK is not None
    monkeypatch.setattr(cache, "_BANK", cache._BANK[: len(cache._ROWS)])
    monkeypatch.setattr(cache, "_BANK_CAPACITY", len(cache._ROWS))
    other = load_split_data(build_world(second, "tcga_ut"), 0, with_test=True)
    np.testing.assert_array_equal(first.evals.test_x, other.evals.test_x)


def test_changed_sources_stop_the_fit(world: dict, monkeypatch) -> None:
    broken = _references(world).assign(bs=1.0)
    monkeypatch.setattr(inputs, "references", lambda dataset: broken)
    with pytest.raises(ValueError, match="bs"):
        fit_split(world, 0, [0])


def test_changed_test_rows_stop_the_record(world: dict) -> None:
    directory = run_dir(lr_paths(intended_config(world))[0], "r1", "ce", None, 0)
    with np.load(directory / EVAL_ARRAYS_NAME) as arrays:
        corrupted = {k: arrays[k].copy() for k in arrays.files}
    corrupted["test_labels"][:] = corrupted["test_labels"][::-1].copy()
    np.savez_compressed(directory / EVAL_ARRAYS_NAME, **corrupted)
    load_readout(load_split_data(world, 0), BALANCED)
    with pytest.raises(ValueError, match="test rows"):
        load_readout(load_split_data(world, 0, with_test=True), BALANCED)


def test_records_match_the_cached_calibrator(world: dict) -> None:
    fit_split(world, 0, [0])
    data = load_split_data(world, 0, with_test=True)
    audit = read_audit(world, REVISED, "mark")
    assert audit is not None
    records._record(data, REVISED, audit["validation_ba"])
    readout = load_readout(data, REVISED)
    val, test = disalign_logits(world, readout.arm, data.evals, readout.head, 3.0, init_seed(0, 0))
    record = read_run_record(record_dir(world, REVISED))
    assert record is not None and record["param"] == 3.0
    np.testing.assert_allclose(record["splits"]["test"]["logits"], test, atol=1e-9)
    assert audit["validation_ba"] == pytest.approx(score(data.evals, val))
    with pytest.raises(ValueError, match="audited"):
        records._record(data, REVISED, audit["validation_ba"] + 1e-6)


def _gate_configs(monkeypatch, scores) -> list[dict]:
    monkeypatch.setattr(records, "load_lock", lambda *_: _lock())
    monkeypatch.setattr(records, "read_audit", scores)
    return [{"dataset": {"name": name}} for name in ("bracs", "tcga_ut")]


def test_gate_requires_every_fit_within_tolerance(tmp_path, monkeypatch) -> None:
    configs = _gate_configs(monkeypatch, lambda *_: {"validation_ba": 50.0 + 5e-9})
    with pytest.raises(ValueError, match="missing, failed or stale"):
        write_records(configs, tmp_path)
    result = check_reproduction(configs, tmp_path)
    assert result["passed"] and result["fits"] == 180
    assert passed_reproduction(configs, tmp_path) == result
    monkeypatch.setattr(records, "load_lock", lambda *_: _lock("new"))
    with pytest.raises(ValueError, match="stale"):
        passed_reproduction(configs, tmp_path)


def test_gate_fails_on_one_discrepancy_or_missing_fit(tmp_path, monkeypatch) -> None:
    def audits(_, fit: Fit, __) -> dict | None:
        return {"validation_ba": 50.0 + 2e-8 * (fit == REVISED)}

    configs = _gate_configs(monkeypatch, audits)
    assert not check_reproduction(configs, tmp_path)["passed"]
    with pytest.raises(ValueError, match="failed"):
        write_records(configs, tmp_path)
    with pytest.raises(ValueError, match="both datasets"):
        check_reproduction(configs[:1], tmp_path)
    monkeypatch.setattr(records, "read_audit", lambda _, fit, __: None if fit == BALANCED else {"validation_ba": 50.0})
    with pytest.raises(ValueError, match="2 missing|1 missing"):
        check_reproduction(configs, tmp_path)

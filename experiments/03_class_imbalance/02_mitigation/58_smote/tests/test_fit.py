"""Protocol, fits, resume and the CE gate on exp-49's synthetic world."""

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

from oko_readout import intended_config

from smote_readout import load_study_config
from smote_readout.fit import fit_shard

import intended_world
from intended_world import build_world, patch_freeze_loader, write_damage_records

CONFIGS = REPO_ROOT / "experiments/03_class_imbalance/02_mitigation/58_smote/configs"


@pytest.fixture
def world(tmp_path, monkeypatch) -> dict:
    patch_freeze_loader(monkeypatch)
    # With exp-49's two patients the tail class has two rows, too few for k = 2.
    monkeypatch.setattr(intended_world, "G", 3)
    exp49 = build_world(tmp_path)
    write_damage_records(exp49, [(0, 0)])
    fit_lr_shard(exp49, 0, 0, "ce")
    config = copy.deepcopy(exp49)
    config["intended_outputs"] = exp49["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "exp58")}
    config["smote"] = {"id": "synthetic", "neighbours": [1, 2]}
    return config


@pytest.mark.parametrize("dataset", ["bracs", "tcga_ut"])
def test_study_config_keeps_the_exp49_design(dataset: str) -> None:
    config = load_study_config(CONFIGS / f"{dataset}.yaml")
    assert config["dataset"]["name"] == dataset
    assert config["smote"]["neighbours"] == [1, 3, 5, 10]
    assert "58_smote" in config["paths"]["outputs"]
    assert "49_intended" in intended_config(config)["paths"]["outputs"]


def test_changed_protocol_is_rejected(tmp_path) -> None:
    own = yaml.safe_load((CONFIGS / "bracs.yaml").read_text(encoding="utf-8"))
    own["protocol"]["neighbours"] = [1, 3, 5]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(own), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        load_study_config(path)


def test_fits_record_every_k_with_real_counts_and_resume(world: dict) -> None:
    assert fit_shard(world, 0, 0) == 2
    assert fit_shard(world, 0, 0) == 0
    reference = run_dir(lr_paths(intended_config(world))[0], "r100", "ce", None, 0)
    directory = run_dir(lr_paths(world)[0], "r100", "smote", 2, 0)
    record, ce = read_run_record(directory), read_run_record(reference)
    assert record is not None and ce is not None
    assert record["class_counts"] == ce["class_counts"]
    selection = json.loads((directory / LAMBDA_NAME).read_text(encoding="utf-8"))
    assert selection["converged"][selection["selected_index"]]
    counts = list(ce["class_counts"].values())
    assert selection["k"] == 2
    assert selection["n_synthetic"] == max(counts) * len(counts) - sum(counts) > 0
    (directory / RUN_RECORD_NAME).unlink()
    assert fit_shard(world, 0, 0) == 1
    again = read_run_record(directory)
    assert again is not None
    stored, refit = (r["splits"]["test"]["logits"] for r in (record, again))
    np.testing.assert_array_equal(refit, stored)


def test_rows_that_differ_from_the_ce_record_stop_the_fit(world: dict) -> None:
    directory = run_dir(lr_paths(intended_config(world))[0], "r100", "ce", None, 0)
    with np.load(directory / EVAL_ARRAYS_NAME) as arrays:
        corrupted = {k: arrays[k].copy() for k in arrays.files}
    corrupted["test_labels"][:] = corrupted["test_labels"][::-1].copy()
    np.savez_compressed(directory / EVAL_ARRAYS_NAME, **corrupted)
    with pytest.raises(ValueError, match="CE record"):
        fit_shard(world, 0, 0)

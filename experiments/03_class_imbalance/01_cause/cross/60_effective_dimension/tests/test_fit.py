"""Nested rows, stored units, resume and analysis inputs on exp-49's synthetic world."""

from __future__ import annotations

import numpy as np
import pytest
from imbalance_benchmark.common import REPO_ROOT, read_run_record

from breadth.fit import init_shard

from intended import damage_dir
from intended.fit_lr import _arm

from prevalence import balanced_of, patients_per_class
from prevalence.fit import _patient_counts, _shard_context, arm_row_index

from dimension import fit, load_study_config, spectrum_path, unit_path
from dimension.fit import fit_shard, nested_rows

from intended_world import build_world, patch_freeze_loader, write_damage_records

CONFIGS = REPO_ROOT / (
    "experiments/03_class_imbalance/01_cause/cross/60_effective_dimension/configs"
)


@pytest.fixture
def world(tmp_path, monkeypatch) -> dict:
    patch_freeze_loader(monkeypatch)
    config = build_world(tmp_path)
    write_damage_records(config, [(0, 0)])
    return {
        **config,
        "paths": {"outputs": str(tmp_path / "exp60")},
        "protocol": {"patients": [1, 2], "components": [2]},
    }


@pytest.mark.parametrize(("name", "total"), [("bracs", 17), ("tcga_ut", 30)])
def test_configs_end_at_the_full_design(name: str, total: int) -> None:
    """The last size is exp-25/26's own number of patients per class."""
    config = load_study_config(CONFIGS / f"{name}.yaml")
    assert config["protocol"]["patients"][-1] == patients_per_class(config) == total
    assert "26_damage" in config["source_outputs"]["damage"] or name == "tcga_ut"


def test_nested_rows_are_the_first_patients_of_the_balanced_arm(world: dict) -> None:
    """Each size equals an allocation of its own first patients, and full size equals exp-25's rows."""
    train, names, _, _ = init_shard(world, 0)
    shard = _shard_context(train, names, 0, 0, patients_per_class(world))
    arm, n = _arm(shard, "r1"), balanced_of(shard.g)
    rows, labels = arm_row_index(train, names, shard.patients, [shard.g * n] * len(names))
    np.testing.assert_array_equal(labels, arm.y)
    np.testing.assert_array_equal(nested_rows(arm.y, shard.g, n), np.arange(len(arm.y)))
    first = [drawn[:1] for drawn in shard.patients]
    expected, _ = arm_row_index(train, names, first, [n] * len(names))
    np.testing.assert_array_equal(rows[nested_rows(arm.y, 1, n)], expected)
    assert _patient_counts(shard.g * n, shard.g) == [n] * shard.g


def test_shard_reproduces_the_stored_fits_and_resumes(world: dict, monkeypatch) -> None:
    """Full-size units give exp-25's predictions; a finished shard fits nothing again."""
    fit_shard(world, 0, 0)
    for unit, arm in (("P2", "r1"), ("r100", "r100")):
        stored = read_run_record(
            damage_dir(world, 0, arm, 0), splits=("test",), array_fields=("preds",)
        )
        assert stored is not None
        with np.load(unit_path(world, unit, 0, 0)) as own:
            chosen = own["test_predictions"][own["selected"]]
            assert own["converged"].all()
            assert own["class_counts"][own["rarest"]] == own["class_counts"].min()
        assert np.mean(chosen == stored["splits"]["test"]["preds"]) == 1
    with np.load(spectrum_path(world, 0, 0)) as spectrum:
        assert 1 < spectrum["pooled_rank"] <= 4
    monkeypatch.setattr(fit, "_fit_unit", None)
    fit_shard(world, 0, 0)


def test_axes_come_from_training_rows_only(world: dict, monkeypatch) -> None:
    """No PCA ever sees more rows than the training set, so no evaluation row is appended."""
    seen = []
    original = fit.principal_axes
    monkeypatch.setattr(
        fit, "principal_axes", lambda x: seen.append(len(x)) or original(x)
    )
    fit_shard(world, 0, 0)
    train_size = 3 * patients_per_class(world) * balanced_of(patients_per_class(world))
    assert max(seen) <= train_size

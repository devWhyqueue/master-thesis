"""Strength selection, ties, fit accounting and the immutable lock."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from imbalance_benchmark.common import REPO_ROOT

from disalign_revision import DIAGNOSTICS, GRIDS, REPORT_DIR, Fit, load_study_config
from disalign_revision.selection import (
    choose,
    diagnostic_scores,
    load_lock,
    lock_path,
    lock_selection,
    planned_fits,
    references,
    selected_gamma,
)

CONFIGS = REPO_ROOT / "experiments/03_class_imbalance/02_mitigation/56_disalign/configs"
DATASETS = ("bracs", "tcga_ut")


@pytest.fixture
def config() -> dict:
    return load_study_config(CONFIGS / "bracs.yaml")


@pytest.fixture
def diagnostics(tmp_path: Path) -> Path:
    target = tmp_path / "diagnostics"
    target.mkdir()
    for name in ("validation.csv", "gamma.csv"):
        shutil.copy(DIAGNOSTICS / name, target / name)
    return target


def _edit(path: Path, change) -> None:
    frame = pd.read_csv(path)
    change(frame).to_csv(path, index=False)


def test_ties_go_to_the_smaller_strength() -> None:
    assert choose({4.0: 40.0, 1.5: 40.0, 2.0: 39.0}) == 1.5
    assert choose({1.5: 40.0, 2.0: 40.0 + 1e-13}) == 1.5
    assert choose({1.5: 40.0, 2.0: 40.0 + 1e-6}) == 2.0


def test_recipe_changes_only_the_learning_rate(config: dict) -> None:
    recipe = {"batch_size": 512, "steps": 200, "lr": 0.01, "weight_decay": 0.0}
    assert config["mitigation"]["train"]["stage2"] == recipe
    assert "49_intended_mitigation" in config["intended_outputs"]
    assert "56_disalign" in config["paths"]["outputs"]


def test_committed_locks_account_for_143_fits() -> None:
    fits: list[Fit] = []
    shared = 0
    for dataset in DATASETS:
        lock = load_lock(load_study_config(CONFIGS / f"{dataset}.yaml"), REPORT_DIR)
        fits += planned_fits(lock)
        shared += sum(
            lock["selection"]["ablation"][k]["gamma"] == lock["selection"]["revised"][k]["gamma"]
            for k in lock["selection"]["revised"]
        )
    assert len(fits) == 143 and shared == 37
    assert sum(f.arm == "r1" for f in fits) == 60


def test_locked_choice_is_the_grid_maximum(config: dict) -> None:
    lock, scores = load_lock(config, REPORT_DIR), diagnostic_scores("bracs")
    for name, grid in GRIDS.items():
        for shard, row in scores.iterrows():
            assert row[selected_gamma(lock, name, shard)] == pytest.approx(row[list(grid)].max())


def test_lock_is_written_once_and_refused_when_stale(
    config: dict, tmp_path: Path, diagnostics: Path
) -> None:
    with pytest.raises(ValueError, match="no selection lock"):
        load_lock(config, tmp_path, diagnostics)
    path = lock_selection(config, tmp_path, diagnostics)
    before = path.read_bytes()
    assert lock_selection(config, tmp_path, diagnostics).read_bytes() == before
    _edit(diagnostics / "gamma.csv", lambda f: f.assign(adam=f.adam + 5 * (f.gamma == 4)))
    with pytest.raises(ValueError, match="stale"):
        lock_selection(config, tmp_path, diagnostics)
    assert path.read_bytes() == before


def test_recipe_change_makes_the_lock_stale(
    config: dict, tmp_path: Path, diagnostics: Path
) -> None:
    lock_selection(config, tmp_path, diagnostics)
    config["mitigation"]["train"]["stage2"]["lr"] = 0.02
    with pytest.raises(ValueError, match="stale"):
        load_lock(config, tmp_path, diagnostics)


def test_edited_selection_is_refused(config: dict, tmp_path: Path) -> None:
    path = lock_selection(config, tmp_path)
    payload = json.loads(path.read_text())
    payload["selection"]["revised"]["0-0"]["gamma"] = 1.5
    lock_path(config, tmp_path).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="stale"):
        load_lock(config, tmp_path)


def test_incomplete_or_inconsistent_diagnostics_are_refused(diagnostics: Path) -> None:
    path = diagnostics / "gamma.csv"
    original = path.read_text()
    first = "split == 0 and draw == 0 and dataset == 'bracs'"
    _edit(path, lambda f: f.drop(f.query(f"{first} and gamma == 3").index))
    with pytest.raises(ValueError, match="incomplete"):
        diagnostic_scores("bracs", diagnostics)
    path.write_text(original)
    _edit(path, lambda f: f.assign(adam=f.adam + 1e-3 * (f.gamma == 2)))
    with pytest.raises(ValueError, match="replays"):
        diagnostic_scores("bracs", diagnostics)
    _edit(diagnostics / "validation.csv", lambda f: f.assign(ce=f.ce + f.gamma))
    with pytest.raises(ValueError, match="reference"):
        references("bracs", diagnostics)

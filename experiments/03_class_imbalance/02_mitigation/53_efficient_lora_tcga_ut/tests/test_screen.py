"""Step-0 candidate and selection, stop rule, lock, task lists, and the 1,200-step schedule."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import lora_tcga.screen as screen
from lora_tcga import CHECKPOINTS, MAX_STEPS
from lora_tcga.screen import compare_step0, confirm_tasks, lock_selection, screen_tasks, stop_decision

from efficient_lora.readout.mlr import CacheArm
from efficient_lora.selection import choose, load_lock
from efficient_lora.training.encoder import seeded_encoder
from efficient_lora.training.recipe import RunSpec
from efficient_lora.training.resume import reusable
from efficient_lora.training.train import Session, _loop


def test_step0_wins_ties_and_loses_to_a_clear_gain() -> None:
    scores = {("A", 0): 73.0, ("A", 150): 73.2, ("A", 600): 73.1, ("A", 1200): 70.0}
    assert choose(scores) == ("A", 0)
    scores[("A", 600)] = 73.5
    assert choose(scores) == ("A", 600)


def test_stop_rule_needs_mean_gain_and_two_positive_splits() -> None:
    assert stop_decision({0: 1.5, 1: 1.5, 2: 0.0})["passed"]
    one_split = stop_decision({0: 4.0, 1: 0.0, 2: 0.0})
    assert one_split["mean_gain"] >= 1.0 and not one_split["passed"]
    small = stop_decision({0: 0.9, 1: 0.9, 2: 0.9})
    assert small["positive_splits"] == 3 and not small["passed"]
    assert not stop_decision({0: 0.0, 1: 0.0, 2: 0.0})["passed"]


def test_step0_refit_must_match_the_exp49_record() -> None:
    stored = {"selected_index": 1, "val_scores": [0.70, 0.73, 0.72]}
    assert compare_step0([0.70, 0.73, 0.72], 1, stored)["passed"]
    assert not compare_step0([0.70, 0.73, 0.7203], 1, stored)["passed"]
    assert not compare_step0([0.70, 0.73, 0.73], 2, stored)["passed"]


def _json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Screening summaries, exp-49 step-0 records and passed refit checks as validation JSON only."""
    config = {"paths": {"outputs": str(tmp_path / "out")}}
    monkeypatch.setattr(screen, "run_root", lambda c, s, a, r, d: tmp_path / "runs" / f"{s}_{d}")
    monkeypatch.setattr(screen, "frozen_dir", lambda c, s, a, m, p, d: tmp_path / "frozen" / f"{s}_{d}")
    for s in range(3):
        _json(tmp_path / "frozen" / f"{s}_0" / "lambda.json", {"selected_index": 0, "val_scores": [0.75]})
        for step in CHECKPOINTS:
            _json(tmp_path / "runs" / f"{s}_0" / f"mlr_{step}.json", {"selected_index": 0, "val_scores": [0.751]})
        _json(tmp_path / "out" / f"step0_check_split={s}.json", {"passed": True})
    return config


def _score(tmp_path: Path, split: int, step: int, val_ba: float) -> None:
    _json(tmp_path / "runs" / f"{split}_0" / f"mlr_{step}.json", {"selected_index": 0, "val_scores": [val_ba / 100]})


def test_step0_lock_stops_and_blocks_confirmation(study: dict) -> None:
    lock_selection(study)
    assert load_lock(study) == {0: ("A", 0), 1: ("A", 0), 2: ("A", 0)}
    with pytest.raises(ValueError, match="stop rule"):
        confirm_tasks(study)


def test_passed_rule_confirms_only_adapted_splits(study: dict, tmp_path: Path) -> None:
    for split in (0, 1):
        _score(tmp_path, split, 600, 77.5)
    lock_selection(study)
    assert load_lock(study) == {0: ("A", 600), 1: ("A", 600), 2: ("A", 0)}
    tasks = confirm_tasks(study)
    assert len(tasks) == 20 and {(t.split, t.stop, t.save_steps, t.max_steps) for t in tasks} == {
        (0, 600, (600,), MAX_STEPS),
        (1, 600, (600,), MAX_STEPS),
    }
    assert reusable(screen_tasks()[0], tasks[0])
    _score(tmp_path, 0, 150, 80.0)
    with pytest.raises(ValueError, match="existing lock"):
        lock_selection(study)


def test_lock_needs_passed_step0_checks(study: dict, tmp_path: Path) -> None:
    _json(tmp_path / "out" / "step0_check_split=2.json", {"passed": False})
    with pytest.raises(ValueError, match="step-0"):
        lock_selection(study)


def test_screening_schedule_spans_1200_steps(tiny_vit: None) -> None:
    config = {"mitigation": {"perf": {"grad_checkpointing": False}}}
    encoder, data_config, dim = seeded_encoder(config, torch.device("cpu"), 1)
    session = Session(encoder, torch.nn.Linear(dim, 3), data_config, torch.device("cpu"), None, None, None)
    y = np.arange(6) % 3
    arm = CacheArm(np.zeros((6, 1)), y, np.array([2, 2, 2]), y.astype(str), [""] * 6)
    specs = screen_tasks()
    assert [(s.split, s.draw, s.arm, s.recipe, s.stop, s.save_steps) for s in specs] == [
        (s, 0, "r100", "A", 1200, (150, 600, 1200)) for s in range(3)
    ]
    assert _loop(session, arm, specs[0])[0].scheduler.T_max == 1200
    assert _loop(session, arm, RunSpec(0, 0, "r100", "A", 150, (150,)))[0].scheduler.T_max == 150

"""Selection rule, lock immutability, gate rule, and run reuse/resume decisions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import efficient_lora.training.resume as resume
import efficient_lora.selection as selection
from efficient_lora import AUDIT_NAME, CHECKPOINTS, RECIPES
from efficient_lora.selection import choose, gate_decision, load_lock, lock_selection
from efficient_lora.training.recipe import RunSpec


def test_best_wins_when_alone_within_tolerance() -> None:
    scores = {("A", 25): 30.0, ("A", 75): 31.0, ("A", 150): 32.0, ("B", 25): 30.0, ("B", 75): 31.5, ("B", 150): 31.7}
    assert choose(scores) == ("A", 150)


def test_earliest_checkpoint_within_quarter_point() -> None:
    scores = {("A", 25): 31.80, ("A", 75): 32.0, ("A", 150): 31.0, ("B", 25): 30.0, ("B", 75): 31.9, ("B", 150): 31.0}
    assert choose(scores) == ("A", 25)


def test_remaining_tie_goes_to_b() -> None:
    scores = {("A", 25): 32.0, ("A", 75): 30.0, ("A", 150): 30.0, ("B", 25): 31.8, ("B", 75): 30.0, ("B", 150): 30.0}
    assert choose(scores) == ("B", 25)


def test_gate_needs_mean_gain_and_two_positive_splits() -> None:
    ref = {(s, d): 30.0 for s in range(3) for d in (1, 2)}
    passing = {(0, 1): 32.0, (0, 2): 32.0, (1, 1): 31.5, (1, 2): 31.5, (2, 1): 29.8, (2, 2): 29.8}
    assert gate_decision(passing, ref)["passed"]
    one_split = {(0, 1): 36.0, (0, 2): 36.0, (1, 1): 29.0, (1, 2): 29.0, (2, 1): 29.0, (2, 2): 29.0}
    assert gate_decision(one_split, ref)["mean_gain"] >= 1.0 and not gate_decision(one_split, ref)["passed"]
    small = {key: 30.9 for key in ref}
    assert gate_decision(small, ref)["positive_splits"] == 3 and not gate_decision(small, ref)["passed"]


def _summary(path: Path, val_ba: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"selected_index": 0, "val_scores": [val_ba / 100.0]}))


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A config whose screening summaries and references exist only as validation JSON (no test files)."""
    config = {"paths": {"outputs": str(tmp_path / "out")}}
    roots = {key: tmp_path / "runs" / "_".join(map(str, key)) for key in [(s, r) for s in range(3) for r in RECIPES]}
    monkeypatch.setattr(selection, "run_root", lambda c, s, a, r, d: roots[(s, r)] / f"draw_{d}")
    monkeypatch.setattr(selection, "record_dir", lambda c, s, a, m, d: tmp_path / "ref" / f"{s}_{d}")
    monkeypatch.setattr(selection, "frozen_dir", lambda c, s, a, m, p, d: tmp_path / "frozen" / f"{s}_{d}")
    monkeypatch.setattr(selection, "study_file", lambda c, name: tmp_path / name)
    for (s, r), root in roots.items():
        for step in CHECKPOINTS:
            _summary(root / "draw_0" / f"mlr_{step}.json", 30.0 + s + (step == 75) + 0.1 * (r == "B"))
    for s in range(3):
        for d in range(3):
            _summary(tmp_path / "ref" / f"{s}_{d}" / "lambda.json", 29.0)
            _summary(tmp_path / "frozen" / f"{s}_{d}" / "lambda.json", 33.0)
    return config


def test_lock_from_validation_only_and_immutable(study: dict, tmp_path: Path) -> None:
    lock_selection(study)
    assert load_lock(study) == {0: ("B", 75), 1: ("B", 75), 2: ("B", 75)}
    lock_selection(study)
    _summary(tmp_path / "runs" / "0_A" / "draw_0" / "mlr_25.json", 40.0)
    with pytest.raises(ValueError, match="existing lock"):
        lock_selection(study)


def _audit(root: Path, spec: RunSpec) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / AUDIT_NAME).write_text(json.dumps({"spec": spec._asdict()}))


def test_finished_screen_run_is_reused_and_only_test_restored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    screen = RunSpec(0, 0, "r100", "B", 150, CHECKPOINTS)
    _audit(tmp_path, screen)
    monkeypatch.setattr(resume, "run_root", lambda *_: tmp_path)
    monkeypatch.setattr(resume, "load_lock", lambda _: {0: ("B", 75)})
    monkeypatch.setattr(resume, "train_run", lambda *_: pytest.fail("finished run retrained"))
    restored = []
    monkeypatch.setattr(resume, "restore_test", lambda c, spec, step: restored.append((spec, step)))
    locked = RunSpec(0, 0, "r100", "B", 75, (75,))
    assert resume.run_task({}, locked) == "restored" and restored == [(screen, 75)]
    (tmp_path / "test_75.pt").touch()
    assert resume.run_task({}, locked) == "complete"
    with pytest.raises(ValueError):
        resume.run_task({}, RunSpec(0, 0, "r100", "B", 50, (50,)))


def test_unfinished_run_trains_with_test_only_at_locked_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(resume, "run_root", lambda *_: tmp_path / "fresh")
    calls = []
    monkeypatch.setattr(resume, "train_run", lambda c, spec, tests: calls.append(tests))
    monkeypatch.setattr(resume, "load_lock", lambda _: None)
    resume.run_task({}, RunSpec(1, 0, "r100", "A", 150, CHECKPOINTS))
    monkeypatch.setattr(resume, "load_lock", lambda _: {1: ("A", 25)})
    resume.run_task({}, RunSpec(1, 3, "r1", "A", 25, (25,)))
    assert calls == [set(), {25}]


def test_phase_task_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(resume.phase_tasks({}, "screen")) == 6
    monkeypatch.setattr(resume, "load_lock", lambda _: None)
    with pytest.raises(ValueError, match="lock"):
        resume.phase_tasks({}, "gate")
    monkeypatch.setattr(resume, "load_lock", lambda _: {0: ("A", 25), 1: ("B", 75), 2: ("B", 150)})
    gate = resume.phase_tasks({}, "gate")
    assert [(t.split, t.draw, t.recipe, t.stop) for t in gate][:2] == [(0, 1, "A", 25), (0, 2, "A", 25)]
    monkeypatch.setattr(resume, "_gate_passed", lambda _: False)
    with pytest.raises(ValueError, match="gate"):
        resume.phase_tasks({}, "confirm")
    monkeypatch.setattr(resume, "_gate_passed", lambda _: True)
    assert len(resume.phase_tasks({}, "confirm")) == 60

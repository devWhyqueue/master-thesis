"""The lock copied from exp-53, the 60-run schedule and the readout shard index."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lora_crt.runs import shard, task, tasks, write_lock

from efficient_lora.selection import load_lock
from efficient_lora.training.recipe import RunSpec
from efficient_lora.training.resume import reusable


def _source(path: Path, steps: tuple[int, int, int]) -> Path:
    selected = {str(s): {"recipe": "A", "step": t} for s, t in enumerate(steps)}
    path.write_text(json.dumps({"screening": {"selection": {"selected": selected}}}))
    return path


def test_lock_copies_a150_and_refuses_anything_else(tmp_path: Path) -> None:
    config = {"paths": {"outputs": str(tmp_path / "out")}}
    with pytest.raises(ValueError, match="no lock"):
        task(config, 0)
    good = _source(tmp_path / "good.json", (150, 150, 150))
    write_lock(config, good)
    write_lock(config, good)
    assert load_lock(config) == {s: ("A", 150) for s in range(3)}
    assert task(config, 59) == tasks()[59]
    with pytest.raises(ValueError, match="not A150"):
        write_lock(config, _source(tmp_path / "bad.json", (150, 150, 0)))


def test_runs_cover_every_shard_and_arm_on_the_screened_trajectory() -> None:
    runs = tasks()
    assert len(runs) == 60
    assert len({(r.split, r.draw, r.arm) for r in runs}) == 60
    assert {(r.recipe, r.stop, r.save_steps, r.max_steps) for r in runs} == {
        ("A", 150, (150,), 1200)
    }
    screened = RunSpec(0, 0, "r100", "A", 1200, (150, 600, 1200), 1200)
    assert reusable(screened, next(r for r in runs if (r.split, r.draw, r.arm) == (0, 0, "r100")))


def test_shard_index_maps_to_split_and_draw() -> None:
    assert [shard(i) for i in (0, 9, 10, 29)] == [(0, 0), (0, 9), (1, 0), (2, 9)]

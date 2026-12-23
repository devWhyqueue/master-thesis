"""Check the update-budget diagnostic without images or a GPU."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import gcl_updates  # noqa: F401
from cuda_updates import POINTS, Monitor, plan
from mitigation import TrainHParams
from mitigation.train.loop import run_training_steps
from budget_summary import collect, gains


def _train(head: torch.nn.Module, monitored: bool) -> Monitor:
    x = torch.randn(40, 3, generator=torch.Generator().manual_seed(1))
    y = (x[:, 0] > 0).long()

    def loss(index: torch.Tensor) -> torch.Tensor:
        """Cross-entropy of one synthetic batch."""
        return torch.nn.functional.cross_entropy(head(x[index]), y[index])

    monitor = Monitor(loss, lambda: {"validation": 0.0}, 20 * 8)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 20)
    recipe = TrainHParams(
        batch_size=8, steps=20, lr=0.1, weight_decay=0.0, micro_batch=4
    )
    sampler = torch.Generator().manual_seed(0)
    step = monitor if monitored else loss
    run_training_steps(np.ones(40), recipe, optimizer, scheduler, sampler, step)
    if monitored:
        monitor.record()
    return monitor


def test_monitor_leaves_training_unchanged() -> None:
    """Scoring adds ten points and does not change the fitted weights."""
    plain = torch.nn.Linear(3, 2)
    watched = copy.deepcopy(plain)
    _train(plain, False)
    curve = _train(watched, True).curve
    assert len(curve) == POINTS
    assert curve[-1]["step_loss"] < curve[0]["step_loss"]
    assert torch.equal(plain.weight, watched.weight)


def test_plan_covers_each_shard_once_per_factor() -> None:
    """Every array index maps to a distinct run."""
    assert len(set(plan("bracs"))) == len(plan("bracs")) == 45
    assert len(set(plan("tcga_ut"))) == len(plan("tcga_ut")) == 18


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [((3.0, 0.5, -0.1), True), ((4.0, -0.1, -0.1), False), ((0.9, 0.9, 0.9), False)],
)
def test_refit_rule(deltas: tuple[float, ...], expected: bool) -> None:
    """Refit needs a mean gain of one point and two positive splits."""
    rows = [
        {"split": s, "factor": f, "validation": 40 + (f == 2) * d}
        for s, d in enumerate(deltas)
        for f in (1, 2)
    ]
    frame = pd.DataFrame(rows)
    for name, value in {"method": "gcl", "dataset": "bracs", "draw": 1}.items():
        frame[name] = value
    frame["fraction"] = 1.0
    assert bool(gains(frame)["refit"].item()) is expected


def test_collect_ignores_an_empty_directory(tmp_path: Path) -> None:
    """No run records give an empty table."""
    assert collect(tmp_path).empty

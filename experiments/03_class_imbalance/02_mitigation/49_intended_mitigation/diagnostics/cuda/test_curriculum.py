"""Check the curriculum screen's design without a GPU or a patient dataset."""

from contextlib import nullcontext

import numpy as np
import pytest
import torch

import curriculum
from controls import RATES
from curriculum import Curriculum, check_sizes, passes, select_rate, trials


def test_growing_checks_and_cutoff() -> None:
    """The original cutoff accepts equality while the reference code rejects it."""
    original, corrected, lower, *_ = trials("bracs", 0.001)
    assert check_sizes(5) == [10, 20, 30, 40, 50, 60]
    assert check_sizes(10)[-1] == 110
    assert check_sizes(5, False) == [10] * 6
    assert passes(6, 10, original)
    assert not passes(6, 10, corrected)
    assert passes(7, 10, corrected)
    assert passes(5, 10, lower)
    assert not passes(4, 10, lower)


def test_tuning_uses_only_ce() -> None:
    """Use one rate for all methods and break ties toward the smaller rate."""
    scores = {
        str(r): {"ce": (2 if i in (1, 2) else 1), "bs": i} for i, r in enumerate(RATES)
    }
    data = [{"scores": scores, "split": s} for s in range(3)]
    assert select_rate(data) == RATES[1]
    with pytest.raises(ValueError):
        select_rate(data[:2])


@pytest.mark.parametrize("dataset", ["bracs", "tcga_ut"])
def test_fixed_grid(dataset: str) -> None:
    """Check that each sensitivity comparison changes one factor."""
    original, corrected, lower, probability, magnitude, legacy, default = trials(
        dataset, 0.001
    )
    assert legacy._replace(name="growing", growing=True) == original
    assert default._replace(name="corrected", rate=0.001) == corrected
    assert original.rate == 0.0001 and original.original_timing
    assert original.probability == corrected.probability
    assert lower._replace(name="corrected", gamma=0.6) == corrected
    assert (
        probability._replace(name="corrected", probability=corrected.probability)
        == corrected
    )
    assert magnitude._replace(name="corrected", scale=10) == corrected
    assert {probability.probability, corrected.probability} == {0.5, 1.0}


@pytest.mark.parametrize("original,updates", [(True, [4, 12]), (False, [0, 8])])
def test_microbatch_timing_and_identity(
    monkeypatch: pytest.MonkeyPatch, original: bool, updates: list[int]
) -> None:
    """Preserve the two update schedules across microbatches at level zero."""
    monkeypatch.setattr(curriculum, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(curriculum, "_load_frozen_encoder", lambda _: (None, {}))
    monkeypatch.setattr(curriculum, "extraction_transform", lambda _: None)
    monkeypatch.setattr(curriculum, "decode_images", lambda *_: torch.zeros(5, 1))
    data = curriculum.Allocation(
        [],
        np.zeros(5, dtype=int),
        np.array([5]),
        torch.zeros(5, 1),
        torch.empty(0),
        np.empty(0),
        np.empty(0),
        0,
    )
    trial = trials("bracs", 0.001)[0 if original else 1]
    state = Curriculum(data, trial, 4)
    seen = []
    monkeypatch.setattr(state, "_update", lambda _: seen.append(state.seen))
    for _ in range(8):
        batch = torch.ones(2, 1)
        state.apply(torch.nn.Identity(), torch.tensor([0, 1]), batch)
        assert torch.all(batch == 1)
    assert seen == updates
    assert state.augmented == 0


@pytest.mark.parametrize(
    "trial_id,expected", [(0, [10, 20, 30, 40]), (1, [10, 20, 30, 40]), (5, [10] * 4)]
)
def test_actual_check_batches(
    monkeypatch: pytest.MonkeyPatch, trial_id: int, expected: list[int]
) -> None:
    """Observe the classifier inputs for a class with fewer rows than each check."""
    monkeypatch.setattr(curriculum, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(torch, "autocast", lambda **_: nullcontext())
    state = Curriculum.__new__(Curriculum)
    state.indices = [torch.arange(5)]
    state.trial = trials("bracs", 0.001)[trial_id]
    state.generator = torch.Generator().manual_seed(7)
    sizes = []

    def _features(rows, levels):
        assert levels == [len(sizes)] * len(rows)
        sizes.append(len(rows))
        return torch.zeros(len(rows), 1)

    monkeypatch.setattr(state, "_augment", _features)
    assert state._passes(torch.nn.Identity(), 0, 3)
    assert sizes == expected

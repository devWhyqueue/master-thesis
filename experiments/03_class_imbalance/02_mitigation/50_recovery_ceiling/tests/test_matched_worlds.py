"""Check the information constraint, decomposition and exact expected optimum."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
import yaml

from matched_worlds.experiment import (
    Protocol, accuracy, ceiling, complete_world, draw_pairs, empirical_classifier,
    simulate, transfer_classifier,
)
from matched_worlds.figure import render


def _protocol() -> Protocol:
    path = Path(__file__).resolve().parents[1] / "configs" / "toy.yaml"
    return Protocol(**yaml.safe_load(path.read_text(encoding="utf-8")))


def test_paired_worlds_hide_disagreements() -> None:
    side, order, noise = draw_pairs(_protocol())
    mask = order < 16
    observed = np.where(mask, -1, side)
    assert np.all(mask.sum(axis=1) == 16)
    worlds = [complete_world(observed, side, noise, q) for q in [0.5, 0.75, 1.0]]
    for truth in worlds:
        np.testing.assert_array_equal(np.where(mask, -1, truth), observed)
    assert np.any(worlds[0] != worlds[-1])
    assert np.all(transfer_classifier(observed).argmax(axis=2) == worlds[-1])
    assert not empirical_classifier(observed, 1)[mask].any()
    assert not empirical_classifier(observed, 100).any()


@pytest.mark.parametrize("q", [0.5, 0.6, 0.75, 1.0])
def test_enumerate_every_missing_region_decision(q: float) -> None:
    truth = np.array([[0, 0], [0, 1]])
    rewards = []
    for decision in product([False, True], repeat=2):
        predictions = np.array([[[True, False], decision]] * 2)
        scores = accuracy(predictions, truth)
        rewards.append((np.dot([q, 1 - q], scores) - 50) / 25)
    assert max(rewards) == pytest.approx(ceiling(0.5, q))


def test_simulation_matches_theory() -> None:
    rows = simulate(_protocol())
    assert len(rows) == 12
    for row in rows:
        missing = row["missing"]
        assert row["ba_balanced_full_pct"] == row["ba_oracle_pct"] == 75
        assert row["ba_frequency_only_pct"] == row["ba_imbalanced_pct"] == 50
        assert row["damage_pp"] == row["frequency_pp"] == 25
        assert row["coverage_pp"] == 25 * missing
        assert row["interaction_pp"] == -row["coverage_pp"]
        assert row["reweighted_pp"] == row["frequency_pp"] + row["interaction_pp"]
        assert row["reweighted_share"] == 1 - missing
        error = abs(row["transfer_share"] - row["expected_ceiling"])
        assert error <= 5 * row["transfer_share_mcse"]


@pytest.mark.parametrize("missing", [1.0, -0.5, 0.123, 31 / 32])
def test_invalid_or_insufficiently_skewed_design(missing: float) -> None:
    with pytest.raises(ValueError):
        Protocol(32, 2, 0, 20, [missing], [0.75])


def test_render_reproducible_draws(tmp_path: Path) -> None:
    protocol = Protocol(4, 15, 10, 100, [0.0, 0.5], [0.5, 0.75, 1.0])
    rows = simulate(protocol)
    assert rows == simulate(protocol)
    render(rows, tmp_path)
    assert (tmp_path / "recovery.pdf").read_bytes().startswith(b"%PDF")
    assert b"<svg" in (tmp_path / "recovery.svg").read_bytes()

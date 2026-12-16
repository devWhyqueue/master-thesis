"""Check the decomposition, the transfer intervention, pairing and the stump selector."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from transfer_prediction.figure import render
from transfer_prediction.prediction import (
    FEATURES, analyze, development_mask, fit_stump, selection,
)
from transfer_prediction.simulation import (
    Population, Protocol, balanced_accuracy, condition_scores, diagnose, estimate,
    geometry, sample, simulate, transfer,
)

POPULATION = Population(minority_count=4, rotation_deg=45.0, separation=2.5, orientation_deg=20.0)


def _protocol() -> Protocol:
    path = Path(__file__).resolve().parents[1] / "configs" / "toy.yaml"
    return Protocol(**yaml.safe_load(path.read_text(encoding="utf-8")))


def _small() -> Protocol:
    return replace(
        _protocol(), populations_per_condition=4, diagnostic_draws=3,
        evaluation_draws=5, test_per_class=40, bootstrap_resamples=50,
    )


def test_decomposition_identity_and_condition_c_is_weighting() -> None:
    protocol = _small()
    scores = condition_scores(POPULATION, protocol, 6, np.random.default_rng(7))
    parts = diagnose(scores)
    total = parts["frequency_pp"] + parts["coverage_pp"] + parts["interaction_pp"]
    assert parts["damage_pp"] == pytest.approx(total)
    rng = np.random.default_rng(7)
    truth = geometry(POPULATION, protocol.principal_sd)
    test = np.concatenate(sample(truth, (40,) * 3, 6, rng), axis=1)
    sample(truth, (32,) * 3, 6, rng)
    counts = protocol.allocation(4)
    means, covs = estimate(sample(truth, counts, 6, rng), protocol.ridge)
    weighting = balanced_accuracy((means, covs), np.zeros(3), test)
    np.testing.assert_array_equal(scores["C"], weighting)
    transferred = balanced_accuracy((means, transfer(covs, counts)), np.zeros(3), test)
    np.testing.assert_array_equal(scores["transfer"], transferred)


def test_transfer_replaces_only_minority_covariance() -> None:
    counts = (44, 44, 8)
    truth = geometry(POPULATION, [1.5, 0.4])
    _, covs = estimate(sample(truth, counts, 3, np.random.default_rng(1)), 0.1)
    moved = transfer(covs, counts)
    np.testing.assert_array_equal(moved[:, :2], covs[:, :2])
    np.testing.assert_allclose(moved[:, 2], covs[:, :2].mean(axis=1))
    assert not np.allclose(moved[:, 2], covs[:, 2])


def test_separated_classes_score_perfectly() -> None:
    truth = geometry(replace(POPULATION, separation=60.0), [1.5, 0.4])
    fit = estimate(sample(truth, (32,) * 3, 2, np.random.default_rng(2)), 0.1)
    test = np.concatenate(sample(truth, (50,) * 3, 2, np.random.default_rng(3)), axis=1)
    np.testing.assert_array_equal(balanced_accuracy(fit, np.zeros(3), test), 100)


def test_paired_draws_reproduce_and_streams_differ() -> None:
    protocol = _small()
    rows = simulate(protocol)
    assert rows == simulate(protocol)
    first = condition_scores(POPULATION, protocol, 3, np.random.default_rng(5))
    second = condition_scores(POPULATION, protocol, 3, np.random.default_rng(6))
    assert not np.array_equal(first["B"], second["B"])
    mask = development_mask(rows, protocol.seed)
    for m in protocol.minority_counts:
        for r in protocol.rotations_deg:
            members = [d for d, x in zip(mask, rows, strict=True)
                       if (x["minority_count"], x["rotation_deg"]) == (m, r)]
            assert sum(members) == len(members) // 2


def test_predictors_never_read_generating_parameters() -> None:
    hidden = {"rotation_deg", "separation", "orientation_deg"}
    assert not hidden & {f for features in FEATURES.values() for f in features}
    rng = np.random.default_rng(0)
    rows = [
        {"coverage_pp": float(c), "frequency_pp": float(rng.normal()),
         "interaction_pp": float(rng.normal()), "gain_pp": 3.0 * (c > 5)}
        for c in rng.uniform(0, 10, 40)
    ]
    stump = fit_stump(rows, FEATURES["decomposition"], 4)
    assert stump.feature == "coverage_pp"
    assert stump.below == 0 and stump.above == 3


def test_stump_respects_minimum_branch_size() -> None:
    rows = [{"damage_pp": float(i), "gain_pp": 10.0 * (i == 0)} for i in range(20)]
    stump = fit_stump(rows, ("damage_pp",), 5)
    assert 4 <= stump.threshold <= 15
    with pytest.raises(ValueError):
        fit_stump(rows, ("damage_pp",), 11)


def test_selection_metrics() -> None:
    gain = np.array([2.0, 0.5, -3.0, 1.5])
    metrics = selection(np.array([1.0, 1.0, 0.0, 0.0]), gain, 1.0)
    assert metrics["precision"] == 0.5 and metrics["recall"] == 0.5
    assert metrics["achieved_gain_pp"] == pytest.approx(2.5 / 4)
    assert metrics["selection_loss_pp"] == pytest.approx(1.5 / 4)
    assert metrics["mae_pp"] == pytest.approx((1 + 0.5 + 3 + 1.5) / 4)


@pytest.mark.parametrize("change", [{"budget": 95}, {"minority_counts": [3]}, {"minority_counts": [1]}])
def test_invalid_protocol(change: dict) -> None:
    with pytest.raises(ValueError):
        replace(_protocol(), **change)


def test_analysis_and_render(tmp_path: Path) -> None:
    protocol = _small()
    rows = simulate(protocol)
    analysis = analyze(rows, protocol)
    assert set(analysis["stumps"]) == set(FEATURES)
    assert len(analysis["relevance"]["conditions"]) == 9
    render(analysis["relevance"]["conditions"], protocol, tmp_path)
    for name in ("conditions", "gain"):
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert b"<svg" in (tmp_path / f"{name}.svg").read_bytes()

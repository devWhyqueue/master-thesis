"""Rules on known curves and AUROC against scikit-learn."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from imbalance_benchmark.analysis.inference.bootstrap import (
    PatientWeights,
    case_class_divisor,
)
from sklearn.metrics import roc_auc_score

from dimension.auroc import auroc_distribution
from dimension.rules import low_dimensional, material, peaking, still_learning


def test_auroc_matches_scikit_learn_under_patient_weights() -> None:
    """Every replicate equals scikit-learn's AUROC with expanded weights, ties included."""
    rng = np.random.default_rng(0)
    patients = rng.integers(0, 12, 200)
    labels = rng.integers(0, 3, 200)
    scores = np.round(rng.random(200) + 0.3 * (labels == 1), 1)
    weights = np.column_stack([np.ones(12), rng.integers(1, 4, (12, 3))]).astype(float)
    divisor = case_class_divisor(patients.astype(str), labels.astype(str))
    ctx = SimpleNamespace(
        weights=PatientWeights(patients, weights), case_class_divisor=divisor
    )
    found = auroc_distribution(ctx, labels, scores, 1)
    expected = [
        roc_auc_score(labels == 1, scores, sample_weight=w[patients] * divisor)
        for w in weights.T
    ]
    np.testing.assert_allclose(found, expected)


def _around(value: float, spread: float = 0.1) -> np.ndarray:
    return np.concatenate([[value], value + np.linspace(-spread, spread, 101)])


def test_material_needs_size_and_a_resolved_interval() -> None:
    """One point is the threshold, and an interval through zero fails."""
    assert material(_around(1.2))["material"]
    assert not material(_around(0.8))["material"]
    assert not material(_around(1.2, spread=3))["material"]


def test_peaking_looks_only_at_steps_around_the_dimension() -> None:
    """A drop far below N = d is ignored; one across it counts."""
    curve = {1: _around(50), 2: _around(40), 3: _around(45), 4: _around(41)}
    found = peaking(curve, {1: 200, 2: 400, 3: 2000, 4: 3000})
    assert list(found) == ["2_to_3", "3_to_4"]
    assert found["3_to_4"]["material"] and not found["2_to_3"]["material"]


def test_low_dimensional_needs_few_components() -> None:
    """The smallest k within one point decides, and it must not exceed d / 10."""
    curve = {10: _around(60), 200: _around(69.5), 500: _around(70)}
    found = low_dimensional(curve, _around(70))
    assert found["smallest_k"] == 200 and found["low_dimensional"]
    del curve[200]
    assert not low_dimensional(curve, _around(70))["low_dimensional"]
    assert low_dimensional({10: _around(60)}, _around(70))["smallest_k"] is None


def test_still_learning_uses_the_last_step() -> None:
    """The gain is the last size minus the one before."""
    curve = {1: _around(10), 2: _around(30), 3: _around(32)}
    assert still_learning(curve)["point"] == 2

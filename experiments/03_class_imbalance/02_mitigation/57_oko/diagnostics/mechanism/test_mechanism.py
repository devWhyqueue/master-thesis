"""Solvers against exp-49's reference solver, and influence against the fitted weights."""

import numpy as np
import torch
from decodability.linear import fit_multinomial_logistic

from intended.fit_lr import ArmData, balanced_weights

from oko_readout.sets import draw_sets, set_means
from geometry import class_moments, signal_and_noise
from run import _residual, same_class_rows
from solvers import (
    SHARE_GRID,
    concentration,
    logistic_path,
    patch_influence,
    ridge_path,
)

COUNTS = np.array([200, 20, 5])


def _arm() -> ArmData:
    y = np.repeat(np.arange(3), COUNTS)
    x = np.eye(3, 5)[y] + np.random.default_rng(0).normal(size=(len(y), 5))
    return ArmData("r100", x, y, COUNTS)


def test_logistic_path_matches_the_reference_solver_with_class_weights() -> None:
    """Weighted fits equal the scikit-learn reference at both penalties."""
    arm = _arm()
    weights = balanced_weights(arm.y, arm.counts, 1.0)
    x, y, w = (torch.from_numpy(v) for v in (arm.x, arm.y, weights))
    for fit, lam in zip(logistic_path(x, y, w, [0.01, 1.0]), (0.01, 1.0)):
        expected = fit_multinomial_logistic(arm.x, arm.y, lam, sample_weight=weights)
        assert fit.converged and fit.lambda_val == lam
        np.testing.assert_allclose(fit.coef, expected.coef, atol=1e-4)


def test_oko_influence_rebuilds_the_class_weights() -> None:
    """Summing patches by their influence gives back the fitted weights."""
    arm, k, lam = _arm(), 2, 0.01
    pairs, rows = draw_sets(arm, k, 2, (0, 0))
    x = torch.from_numpy(set_means(arm.x, rows))
    data = (x, torch.from_numpy(pairs), torch.ones(len(x), dtype=x.dtype))
    fit = logistic_path(*data, [lam])[0]
    influence = patch_influence(
        _residual(fit, *data), torch.from_numpy(rows), len(arm.y)
    )
    rebuilt = influence.numpy().T @ arm.x / (lam * len(x) * (k + 2))
    np.testing.assert_allclose(rebuilt, fit.coef, atol=1e-3)


def test_ridge_solves_the_weighted_normal_equations() -> None:
    """A vanishing penalty gives the weighted least-squares solution."""
    arm = _arm()
    weights = balanced_weights(arm.y, arm.counts, 1.0)
    x, y, w = (torch.from_numpy(v) for v in (arm.x, arm.y, weights))
    fit = ridge_path(x, y, w, [1e-9])[0]
    root = np.sqrt(weights)[:, None]
    design = np.column_stack([arm.x, np.ones(len(arm.y))])
    expected = np.linalg.lstsq(design * root, np.eye(3)[arm.y] * root, rcond=None)[0].T
    np.testing.assert_allclose(fit.coef, expected[:, :-1], atol=1e-6)
    np.testing.assert_allclose(fit.intercept, expected[:, -1], atol=1e-6)


def test_same_class_control_keeps_the_pair_and_removes_other_classes() -> None:
    """Only the odd-class members change, and all sets become pure."""
    arm = _arm()
    pairs, rows = draw_sets(arm, 2, 2, (0, 0))
    swapped = same_class_rows(arm.y, pairs, rows, np.random.default_rng(0))
    np.testing.assert_array_equal(swapped[:, :2], rows[:, :2])
    assert (arm.y[swapped] == pairs[:, None]).all()


def test_concentration_of_equal_and_single_patch_influence() -> None:
    """Equal influence gives the diagonal; a single patch holds everything."""
    equal, single = concentration(np.full(20, -2.0)), concentration(np.eye(20)[0])
    np.testing.assert_allclose(equal["curve"], SHARE_GRID)
    assert equal["effective"] == 1.0
    assert single["effective"] == 1 / 20 and np.asarray(single["curve"])[1] == 1.0


def test_signal_and_noise_equal_the_variances_of_the_class_scores() -> None:
    """The closed form equals the score variances computed patch by patch."""
    y = np.repeat(np.arange(3), 50)
    x = np.eye(3, 5)[y] + np.random.default_rng(1).normal(size=(150, 5))
    coef = torch.from_numpy(np.random.default_rng(2).normal(size=(3, 5)))
    found = signal_and_noise(
        coef, *class_moments(torch.from_numpy(x), torch.from_numpy(y), 3)
    )
    direction = (coef - coef.mean(0)).numpy()
    scores = (x @ direction.T / np.linalg.norm(direction)).reshape(3, 50, 3)
    np.testing.assert_allclose(found["signal"], scores.mean(1).var(0).sum())
    np.testing.assert_allclose(found["noise"], scores.var(1).mean(0).sum())

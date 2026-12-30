"""The rotated GPU solver against exp-25's solver, and effective rank on known spectra."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from decodability.linear import fit_multinomial_logistic

from dimension.solver import effective_rank, logistic_path, principal_axes


def _rows(n: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = np.arange(n) % 3
    return np.eye(3, dim)[y] + rng.normal(size=(n, dim)) * np.geomspace(1, 0.01, dim), y


@pytest.mark.parametrize("n", [30, 300])
def test_path_equals_the_reference_below_and_above_the_dimension(n: int) -> None:
    """Rotation, rank truncation and preconditioning leave the penalized optimum unchanged."""
    x, y = _rows(n, 60)
    rows = torch.from_numpy(x)
    lambdas = (1e-4, 1e-2, 1.0)
    fits = logistic_path(rows, torch.from_numpy(y), principal_axes(rows), lambdas)
    for fit, lam in zip(fits, lambdas):
        expected = fit_multinomial_logistic(x, y, lam)
        assert fit.converged and fit.lambda_val == lam
        np.testing.assert_allclose(fit.coef, expected.coef, atol=2e-4)
        own, reference = (x @ f.coef.T + f.intercept for f in (fit, expected))
        centred = [s - s.mean(1, keepdims=True) for s in (own, reference)]
        np.testing.assert_allclose(*centred, atol=1e-3)


def test_barely_penalized_path_converges() -> None:
    """The smallest lambda of the grid reaches the gradient tolerance on separable rows."""
    x, y = _rows(30, 60)
    rows = torch.from_numpy(x)
    fit = logistic_path(rows, torch.from_numpy(y), principal_axes(rows), (1e-6, 1e-3))[0]
    assert fit.converged
    assert ((x @ fit.coef.T + fit.intercept).argmax(1) == y).all()


def test_top_components_leave_no_weight_outside_their_span() -> None:
    """A top-k fit uses only the k directions of largest training variance."""
    x, y = _rows(300, 20)
    rows = torch.from_numpy(x)
    axes = principal_axes(rows)
    fit = logistic_path(rows, torch.from_numpy(y), axes.top(4), (1e-2,))[0]
    np.testing.assert_allclose(fit.coef @ axes.vectors[:, 4:].numpy(), 0, atol=1e-12)
    assert (np.diff(axes.variances.numpy()) <= 0).all()


def test_effective_rank_of_known_spectra() -> None:
    """Even variance gives the dimension, one direction gives one, no variance gives one."""
    assert effective_rank(np.ones(7)) == pytest.approx(7)
    assert effective_rank(np.array([3.0, 0.0])) == pytest.approx(1)
    assert effective_rank(np.zeros(4)) == 1

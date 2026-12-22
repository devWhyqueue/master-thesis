"""Numerical checks against the existing DisAlign calibration module."""

import numpy as np
import pytest
import torch
from torch.nn.functional import cross_entropy

from calibration import Batch, class_weights, fit, objective
from mitigation.methods import DisAlign


def _batch() -> Batch:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(60, 4, dtype=torch.float64, generator=generator)
    logits = torch.randn(60, 3, dtype=torch.float64, generator=generator)
    labels = torch.arange(60).remainder(5).clamp(max=2)
    return Batch(x, logits, labels, class_weights(np.bincount(labels), 1.5, x.device))


def test_gradient_matches_exp40() -> None:
    """Check all three parameter blocks away from the zero-gradient initial gate."""
    batch = _batch()
    model = DisAlign(4, 3).double()
    theta = np.linspace(-0.2, 0.6, 10)
    torch.nn.utils.vector_to_parameters(torch.from_numpy(theta), model.parameters())
    calibrated = model(batch.x, batch.logits)
    expected = cross_entropy(calibrated, batch.labels, weight=batch.weights)
    loss, grad = objective(theta, batch)
    gradients = torch.autograd.grad(expected, tuple(model.parameters()))
    assert loss == pytest.approx(expected.item())
    np.testing.assert_allclose(grad, torch.cat(gradients).numpy(), atol=1e-12)


def test_lbfgs_optimizes_weighted_loss() -> None:
    """Verify that prediction uses the fitted iterate and the true weighted loss decreases."""
    batch = _batch()
    model, stats = fit(batch)
    actual = cross_entropy(
        model(batch.x, batch.logits), batch.labels, weight=batch.weights
    )
    assert stats["loss"] == pytest.approx(actual.item())
    assert stats["loss"] < stats["initial_loss"]
    assert stats["converged"]

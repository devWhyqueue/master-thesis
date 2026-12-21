"""Check the iterative logistic readout and the fixed training budget."""

from pathlib import Path

import numpy as np
import pytest
import torch
from decodability.linear import fit_multinomial_logistic

from breadth import LAMBDAS
from intended.fit_lr import PATH_NAME
from intended.lam import save_path
from logistic import Head, fit_head, objective, stored_head
from refit import Data, Refits, update_level


@pytest.mark.parametrize("condition", [False, True])
def test_logistic_reference(tmp_path: Path, condition: bool) -> None:
    """Compare converged predictions and coefficients with the experiment's solver."""
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(60, 5, dtype=torch.float64, generator=gen)
    y = torch.arange(60) % 3
    y[:16] = 0
    ref = fit_multinomial_logistic(x.numpy(), y.numpy(), 0.01)
    head = fit_head(x, y, 0.01, condition=condition)
    np.testing.assert_allclose(head.weights[:-1].numpy(), ref.coef.T, atol=2e-6)
    np.testing.assert_allclose(head.weights[-1].numpy(), ref.intercept, atol=2e-6)
    expected = (x.numpy() @ ref.coef.T + ref.intercept).argmax(1)
    np.testing.assert_array_equal(head.predict(x).numpy(), expected)
    save_path(tmp_path / PATH_NAME, [ref] * len(LAMBDAS))
    cached = stored_head(tmp_path, x, y, head)
    np.testing.assert_array_equal(cached.predict(x).numpy(), expected)
    with pytest.raises(ValueError, match="Different initial training predictions"):
        stored_head(tmp_path, x, y, head._replace(weights=-head.weights))


def test_logistic_gradient() -> None:
    """Check that the loss and its gradient agree and the bias is unpenalized."""
    x = torch.arange(6, dtype=torch.float64).reshape(3, 2) / 4
    y = torch.eye(3, dtype=torch.float64)
    w = torch.linspace(-1, 1, 9, dtype=torch.float64, requires_grad=True)
    loss, gradient = objective(w.detach().numpy(), x, y, 0.25)
    coeff = w.reshape(3, 3)
    logits = x @ coeff[:-1] + coeff[-1]
    expected = (
        torch.nn.functional.cross_entropy(logits, y) + 0.125 * coeff[:-1].square().sum()
    )
    expected.backward()
    assert loss == pytest.approx(expected.item())
    assert w.grad is not None
    np.testing.assert_allclose(gradient, w.grad.numpy(), atol=1e-12)


def test_level_update() -> None:
    """All lower levels must pass the increasing sample checks."""
    assert update_level(0, [6]) == 0
    assert update_level(2, [8, 12]) == 1
    assert update_level(2, [8, 13, 19]) == 3
    assert update_level(10, list(range(10, 111, 10))) == 10
    with pytest.raises(ValueError):
        update_level(2, [8, 13])


def test_fresh_views(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each round starts from the original features without stacking extra rows."""
    x = torch.arange(8, dtype=torch.float64).reshape(4, 2)
    y = torch.tensor([0, 1, 0, 1])
    data = Data(x, x, y, x, y.numpy(), np.arange(4))
    state = Refits(data, torch.nn.Identity(), {}, 1.0)
    head = Head(torch.zeros(3, 2), 1.0, 1, 0.0)
    monkeypatch.setattr(state, "_next", lambda _, c: c)
    monkeypatch.setattr(state, "_views", lambda rows, level: x[rows] + level)
    changed, n = state.training_set(head)
    assert n == 2
    torch.testing.assert_close(changed, x + y[:, None])
    state.probability = 0.0
    fresh, n = state.training_set(head)
    assert n == 0
    torch.testing.assert_close(fresh, x)

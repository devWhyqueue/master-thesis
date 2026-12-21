"""Float64 L-BFGS fits of exp-49's mean cross-entropy objective on frozen features."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from breadth import LAMBDAS, MAX_ITER, TOLERANCE
from intended.fit_lr import PATH_NAME
from intended.lam import load_path


class Head(NamedTuple):
    """Coefficients followed by the unpenalized intercept in the last row."""

    weights: torch.Tensor
    penalty: float
    iterations: int
    gradient: float

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """Return the index of the largest logit."""
        return (features.double() @ self.weights[:-1] + self.weights[-1]).argmax(1)


def objective(
    theta: np.ndarray, x: torch.Tensor, targets: torch.Tensor, penalty: float
) -> tuple[float, np.ndarray]:
    """Evaluate the average loss and gradient with the penalty applied only to slopes."""
    weights = torch.as_tensor(theta, device=x.device).reshape(x.shape[1] + 1, -1)
    loss, gradient = _evaluate(weights, x, targets, penalty)
    return loss.item(), gradient.cpu().numpy().ravel()


def _evaluate(
    weights: torch.Tensor, x: torch.Tensor, targets: torch.Tensor, penalty: float
) -> tuple[torch.Tensor, torch.Tensor]:
    w = weights[:-1]
    logp = torch.log_softmax(x @ w + weights[-1], 1)
    loss = -(logp * targets).sum() / len(x) + 0.5 * penalty * w.square().sum()
    residual = (logp.exp() - targets) / len(x)
    gradient = torch.cat((x.T @ residual + penalty * w, residual.sum(0, keepdim=True)))
    return loss, gradient


def _transform(x: torch.Tensor, classes: int, penalty: float) -> torch.Tensor:
    design = torch.cat((x, torch.ones_like(x[:, :1])), 1)
    curvature = design.T @ design / (len(x) * classes)
    curvature.diagonal()[:-1].add_(penalty)
    factor = torch.linalg.cholesky(curvature)
    eye = torch.eye(len(factor), dtype=x.dtype, device=x.device)
    return torch.linalg.solve_triangular(factor.T, eye, upper=True)


def _conditioned(
    theta: np.ndarray,
    x: torch.Tensor,
    y: torch.Tensor,
    penalty: float,
    transform: torch.Tensor,
) -> tuple[float, np.ndarray]:
    z = torch.as_tensor(theta, device=x.device).reshape(len(transform), -1)
    weights = transform @ z
    loss, jac = _evaluate(weights, x, y, penalty)
    return loss.item(), (transform.T @ jac).cpu().numpy().ravel()


def _options(condition: bool) -> dict:
    return {
        "gtol": TOLERANCE / 100 if condition else TOLERANCE,
        "ftol": 64 * np.finfo(float).eps,
        "maxiter": 5 * MAX_ITER if condition else MAX_ITER,
        "maxfun": 10 * MAX_ITER if condition else 15000,
        "maxls": 50,
    }


def fit_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    penalty: float,
    *,
    condition: bool = False,
) -> Head:
    """Solve from zero with the exp-49 gradient target and check the final residual."""
    y = torch.nn.functional.one_hot(labels).double()
    x = features.double()
    initial = np.zeros((features.shape[1] + 1) * y.shape[1], dtype=np.float64)
    transform = _transform(x, y.shape[1], penalty) if condition else None
    args = (x, y, penalty)
    with threadpool_limits(limits=1, user_api="blas"):
        result = minimize(
            _conditioned if condition else objective,
            initial,
            args=(*args, transform) if condition else args,
            jac=True,
            method="L-BFGS-B",
            options=_options(condition),
        )
    weights = torch.as_tensor(result.x, device=features.device).reshape(-1, y.shape[1])
    if transform is not None:
        weights = transform @ weights
    gradient = float(_evaluate(weights, *args)[1].abs().max().item())
    if not result.success or not np.isfinite(gradient) or gradient > 1e-5:
        raise RuntimeError(f"L-BFGS stopped at {gradient}: {result.message}")
    return Head(weights, penalty, int(result.nit), gradient)


def stored_head(
    folder: Path, features: torch.Tensor, labels: torch.Tensor, refit: Head
) -> Head:
    """Verify the original CE weights and compare the predictions used at level zero."""
    fit = load_path(folder / PATH_NAME)[LAMBDAS.index(refit.penalty)]
    if not fit.converged or fit.lambda_val != refit.penalty or fit.weighted:
        raise ValueError("Invalid cached CE fit")
    theta = np.vstack((fit.coef.T, fit.intercept))
    y = torch.nn.functional.one_hot(labels).double()
    _, jac = objective(theta.ravel(), features.double(), y, fit.lambda_val)
    weights = torch.as_tensor(theta, device=features.device)
    head = Head(weights, fit.lambda_val, fit.n_iter, float(np.abs(jac).max()))
    if not np.isfinite(head.gradient) or head.gradient > 1e-5:
        raise ValueError("Cached CE gradient exceeds tolerance")
    disagreements = int((refit.predict(features) != head.predict(features)).sum())
    if disagreements:
        raise ValueError(
            f"Different initial training predictions on {disagreements} rows"
        )
    return head

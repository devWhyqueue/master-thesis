"""GPU solvers of the mechanism check and the influence of each training patch on its class weights."""

from __future__ import annotations

import numpy as np
import torch
from decodability.linear import LinearFitResult

__all__ = ["concentration", "logistic_path", "patch_influence", "ridge_path"]

GRADIENT_TOL = 1e-6
MAX_ITER = 5000
LOSS_SCALE = 1e6
SHARE_GRID = np.linspace(0.0, 1.0, 21)


def _result(
    coef: torch.Tensor, intercept: torch.Tensor, lam: float, converged: bool
) -> LinearFitResult:
    return LinearFitResult(
        coef=coef.detach().cpu().numpy().copy(),
        intercept=intercept.detach().cpu().numpy().copy(),
        lambda_val=lam,
        c_val=float("nan"),
        solver="torch",
        precision="float64",
        tolerance=GRADIENT_TOL,
        solver_tolerance=GRADIENT_TOL,
        max_iter=MAX_ITER,
        n_iter=0,
        objective=float("nan"),
        converged=converged,
        weighted=False,
    )


def _minimize(
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    params: list[torch.Tensor],
    lam: float,
) -> bool:
    """L-BFGS on exp-49's objective, in place; whether the gradient tolerance was reached.

    The loss is scaled up because torch drops curvature updates below an absolute 1e-10.
    """
    x, y, weights = data
    coef, bias = params
    optimizer = torch.optim.LBFGS(
        params,
        max_iter=MAX_ITER,
        tolerance_grad=GRADIENT_TOL * LOSS_SCALE,
        tolerance_change=0.0,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        """Penalized loss; leaves its gradient on the parameters."""
        optimizer.zero_grad()
        scores = x @ coef.T + bias
        losses = torch.nn.functional.cross_entropy(scores, y, reduction="none")
        loss = (weights * losses).mean() + lam / 2 * coef.square().sum()
        loss = LOSS_SCALE * loss
        loss.backward()
        return loss

    optimizer.step(closure)
    closure()
    largest = max(float(p.grad.abs().max()) for p in params if p.grad is not None)
    return largest <= GRADIENT_TOL * LOSS_SCALE


def logistic_path(
    x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, lambdas: list[float]
) -> list[LinearFitResult]:
    """exp-49's objective, ``sum(w * CE) / N + lam / 2 * |W|^2``, from the largest lambda down."""
    n_classes = int(y.max()) + 1
    coef = torch.zeros(n_classes, x.shape[1], dtype=x.dtype, device=x.device)
    bias = torch.zeros(n_classes, dtype=x.dtype, device=x.device)
    params = [coef.requires_grad_(), bias.requires_grad_()]
    fits = {}
    for lam in sorted(lambdas, reverse=True):
        converged = _minimize((x, y, weights), params, lam)
        fits[lam] = _result(coef, bias, lam, converged)
    return [fits[lam] for lam in lambdas]


def ridge_path(
    x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, lambdas: list[float]
) -> list[LinearFitResult]:
    """Weighted least squares on one-hot targets; lambda is in units of the mean feature variance."""
    targets = torch.nn.functional.one_hot(y).to(x.dtype)
    share = (weights / weights.sum())[:, None]
    x_mean, t_mean = (share * x).sum(0), (share * targets).sum(0)
    centred = x - x_mean
    gram = centred.T @ (share * centred)
    cross = centred.T @ (share * (targets - t_mean))
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    scale = gram.diagonal().mean()
    fits = []
    for lam in lambdas:
        coef = torch.linalg.solve(gram + lam * scale * eye, cross).T
        fits.append(_result(coef, t_mean - coef @ x_mean, lam, True))
    return fits


def patch_influence(
    residual: torch.Tensor, rows: torch.Tensor, n_patches: int
) -> torch.Tensor:
    """Net coefficient of every patch in every class weight vector, up to one common factor.

    At the optimum ``lam * W_c`` is the sum of ``residual[s, c] * x`` over training rows, and a set
    passes its residual to each of its members (``rows``: members per training row).
    """
    total = residual.new_zeros(n_patches, residual.shape[1])
    for members in rows.T:
        total.index_add_(0, members, residual)
    return total


def concentration(influence: np.ndarray) -> dict[str, list[float] | float]:
    """How evenly one class's own patches share the influence on its weight vector.

    ``curve``: influence share of the most influential patches, at ``SHARE_GRID`` patch shares.
    ``effective``: ``(sum |a|)^2 / sum a^2`` over the patch count; 1 if all patches count equally.
    """
    size = np.sort(np.abs(influence))[::-1]
    held = np.concatenate([[0.0], np.cumsum(size) / size.sum()])
    grid = np.linspace(0.0, 1.0, len(held))
    return {
        "curve": np.interp(SHARE_GRID, grid, held).tolist(),
        "effective": float(size.sum() ** 2 / np.square(size).sum() / len(size)),
    }

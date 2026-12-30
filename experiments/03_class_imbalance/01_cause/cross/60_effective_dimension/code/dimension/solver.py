"""Principal axes of the training rows and the L2-penalized logistic path fitted along them."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from decodability.linear import LinearFitResult

from breadth import TOLERANCE

__all__ = ["Axes", "effective_rank", "logistic_path", "principal_axes"]

MAX_NEWTON = 100
MAX_CG = 2000
MIN_STEP = 1e-10
ROUNDING = 1e-14
RANK_TOLERANCE = 1e-12


class Axes(NamedTuple):
    """Mean, eigenvalues (descending) and eigenvectors (columns) of a covariance matrix."""

    mean: torch.Tensor
    variances: torch.Tensor
    vectors: torch.Tensor

    def top(self, k: int) -> "Axes":
        """The ``k`` directions of largest variance."""
        return Axes(self.mean, self.variances[:k], self.vectors[:, :k])


def principal_axes(x: torch.Tensor) -> Axes:
    """All directions in which the rows vary; dropping the others does not change a penalized fit."""
    mean = x.mean(0)
    centred = x - mean
    variances, vectors = torch.linalg.eigh(centred.T @ centred / len(x))
    kept = variances.flip(0) > RANK_TOLERANCE * variances[-1]
    return Axes(mean, variances.flip(0)[kept], vectors.flip(1)[:, kept])


def effective_rank(variances: np.ndarray) -> float:
    """Exponential of the entropy of the normalized eigenvalues (exp-01)."""
    share = variances[variances > 0] / variances[variances > 0].sum()
    return float(np.exp(-(share * np.log(share)).sum())) if len(share) else 1.0


class _Problem(NamedTuple):
    """Mean cross-entropy plus ``lam / 2 * |W|^2``; a parameter block is ``W`` with the bias last."""

    z: torch.Tensor
    y: torch.Tensor
    variances: torch.Tensor
    lam: float

    def scores(self, block: torch.Tensor) -> torch.Tensor:
        """Class scores of every row."""
        return self.z @ block[:, :-1].T + block[:, -1]

    def loss(self, block: torch.Tensor) -> float:
        """The penalized objective."""
        fit = torch.nn.functional.cross_entropy(self.scores(block), self.y)
        return float(fit + self.lam / 2 * block[:, :-1].square().sum())

    def pull_back(self, residual: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
        """Gradient of the block for one residual per row and class, penalty included."""
        weights = residual.T @ self.z / len(self.z) + self.lam * block[:, :-1]
        return torch.cat([weights, residual.mean(0)[:, None]], 1)

    def curvature(self, shares: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        """Hessian times ``step`` at class probabilities ``shares``."""
        change = self.scores(step)
        change = shares * (change - (shares * change).sum(1, keepdim=True))
        return self.pull_back(change, step)

    def preconditioner(self, shares: torch.Tensor) -> torch.Tensor:
        """Inverse of the Hessian's diagonal, with rows and directions taken as independent."""
        spread = (shares * (1 - shares)).mean(0)[:, None].clamp_min(1e-12)
        return torch.cat([1 / (spread * self.variances + self.lam), 1 / spread], 1)


def _newton_step(
    problem: _Problem, shares: torch.Tensor, gradient: torch.Tensor
) -> torch.Tensor:
    """Preconditioned conjugate gradients on the Newton system."""
    inverse = problem.preconditioner(shares)
    step, left = torch.zeros_like(gradient), -gradient
    scaled = inverse * left
    direction, energy = scaled, (left * scaled).sum()
    target = energy * min(0.01, float(gradient.norm()))
    for _ in range(MAX_CG):
        bent = problem.curvature(shares, direction)
        size = energy / (direction * bent).sum()
        step, left = step + size * direction, left - size * bent
        scaled = inverse * left
        previous, energy = energy, (left * scaled).sum()
        if energy <= target:
            break
        direction = scaled + energy / previous * direction
    return step


def _line_search(
    problem: _Problem, block: torch.Tensor, gradient: torch.Tensor, step: torch.Tensor
) -> torch.Tensor:
    """Halve the step until the loss falls; changes below rounding error count as a fall."""
    loss, slope = problem.loss(block), float((gradient * step).sum())
    size = 1.0
    while (
        problem.loss(block + size * step) > loss + 1e-4 * size * slope + ROUNDING * loss
    ):
        size /= 2
        if size < MIN_STEP:
            break
    return block + size * step


def _minimize(problem: _Problem, block: torch.Tensor) -> tuple[torch.Tensor, bool, int]:
    """Newton's method until the largest gradient entry reaches exp-25's tolerance."""
    targets = torch.nn.functional.one_hot(problem.y, len(block)).to(block.dtype)
    for iteration in range(MAX_NEWTON):
        shares = problem.scores(block).softmax(1)
        gradient = problem.pull_back(shares - targets, block)
        if float(gradient.abs().max()) <= TOLERANCE:
            return block, True, iteration
        step = _newton_step(problem, shares, gradient)
        block = _line_search(problem, block, gradient, step)
    return block, False, MAX_NEWTON


def _in_feature_space(
    axes: Axes, block: torch.Tensor, lam: float, end: tuple[bool, int]
) -> LinearFitResult:
    weights = block[:, :-1] @ axes.vectors.T
    return LinearFitResult(
        coef=weights.cpu().numpy(),
        intercept=(block[:, -1] - weights @ axes.mean).cpu().numpy(),
        lambda_val=lam,
        c_val=float("nan"),
        solver="newton-cg",
        precision="float64",
        tolerance=TOLERANCE,
        solver_tolerance=TOLERANCE,
        max_iter=MAX_NEWTON,
        n_iter=end[1],
        objective=float("nan"),
        converged=end[0],
        weighted=False,
    )


def logistic_path(
    x: torch.Tensor, y: torch.Tensor, axes: Axes, lambdas: tuple[float, ...]
) -> list[LinearFitResult]:
    """Exp-25's objective ``mean CE + lam / 2 * |W|^2`` on the given axes, largest lambda first."""
    z = (x - axes.mean) @ axes.vectors
    block = z.new_zeros(int(y.max()) + 1, z.shape[1] + 1)
    fits = {}
    for lam in sorted(lambdas, reverse=True):
        block, converged, steps = _minimize(_Problem(z, y, axes.variances, lam), block)
        fits[lam] = _in_feature_space(axes, block, lam, (converged, steps))
    return [fits[lam] for lam in lambdas]

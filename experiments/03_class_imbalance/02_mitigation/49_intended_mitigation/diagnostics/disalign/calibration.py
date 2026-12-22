"""Full-batch DisAlign on frozen logits with a SciPy line search in float64."""

from __future__ import annotations

from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn.functional import cross_entropy

from breadth import MAX_ITER, TOLERANCE
from mitigation.methods import DisAlign, disalign_class_weights


class Batch(NamedTuple):
    """Fixed empirical training rows and a normalized inverse-frequency loss."""

    x: torch.Tensor
    logits: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor


def objective(theta: np.ndarray, batch: Batch) -> tuple[float, np.ndarray]:
    """Evaluate the same residual scale, bias and confidence model as exp-40."""
    params = torch.as_tensor(theta, device=batch.x.device).requires_grad_()
    classes = batch.logits.shape[1]
    alpha, beta, direction = params.split([classes, classes, batch.x.shape[1]])
    gate = (batch.x @ direction).sigmoid()[:, None]
    logits = (1 + gate * alpha) * batch.logits + gate * beta
    loss = cross_entropy(logits, batch.labels, weight=batch.weights)
    (gradient,) = torch.autograd.grad(loss, params)
    return loss.item(), gradient.cpu().numpy()


def fit(batch: Batch) -> tuple[DisAlign, dict]:
    """Start at the identity and record the actual stopping condition for each fit."""
    dim, classes = batch.x.shape[1], batch.logits.shape[1]
    initial = np.zeros(dim + 2 * classes)
    result = minimize(
        objective,
        initial,
        args=(batch,),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": TOLERANCE, "ftol": 0.0, "maxiter": MAX_ITER, "maxls": 50},
    )
    model = DisAlign(dim, classes).double().to(batch.x.device)
    params = torch.as_tensor(result.x, device=batch.x.device)
    torch.nn.utils.vector_to_parameters(params, model.parameters())
    gradient = float(np.abs(result.jac).max())
    return model, dict(
        iterations=result.nit,
        status=str(result.message),
        gradient=gradient,
        converged=gradient <= TOLERANCE,
        loss=float(result.fun),
        initial_loss=objective(initial, batch)[0],
        gate=(batch.x @ model.v.detach()).sigmoid().mean().item(),
    )


def class_weights(
    counts: np.ndarray, gamma: float, device: torch.device
) -> torch.Tensor:
    """Match the thesis weights without reducing them to single precision."""
    return torch.as_tensor(disalign_class_weights(counts, gamma), device=device)

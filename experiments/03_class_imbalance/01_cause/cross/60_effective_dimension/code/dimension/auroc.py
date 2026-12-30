"""One-vs-rest AUROC under patient resampling, every patient counting equally within its class."""

from __future__ import annotations

import numpy as np
from imbalance_benchmark.analysis.inference.context import BootstrapContext

__all__ = ["auroc_distribution"]


def _pair_wins(
    scores: np.ndarray, positive: np.ndarray, values: np.ndarray, patients: np.ndarray
) -> np.ndarray:
    """Weighted wins of each positive patient over each negative patient; ties count one half."""
    n_patients = int(patients.max()) + 1
    wins = np.zeros((n_patients, n_patients))
    rivals, rival_values = scores[~positive], values[~positive]
    for patient in np.unique(patients[positive]):
        own = positive & (patients == patient)
        order = np.argsort(scores[own])
        held = np.concatenate([[0.0], np.cumsum(values[own][order])])
        ranked = scores[own][order]
        below = held[np.searchsorted(ranked, rivals, side="left")]
        upto = held[np.searchsorted(ranked, rivals, side="right")]
        above = held[-1] - (below + upto) / 2
        wins[patient] = np.bincount(
            patients[~positive], above * rival_values, minlength=n_patients
        )
    return wins


def auroc_distribution(
    ctx: BootstrapContext, labels: np.ndarray, scores: np.ndarray, target: int
) -> np.ndarray:
    """AUROC of class ``target`` per bootstrap replicate; replicate 0 is the observed cohort."""
    positive, values = labels == target, np.asarray(ctx.case_class_divisor, np.float64)
    used, patients = np.unique(ctx.weights.row_patient, return_inverse=True)
    weights = ctx.weights.patient[used]
    wins = _pair_wins(scores, positive, values, patients)
    won = (weights * (wins @ weights)).sum(axis=0)
    total = ctx.weights.sums(values, positive) * ctx.weights.sums(values, ~positive)
    return won / total

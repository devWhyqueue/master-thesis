"""OKO sets and the exact reduction of their hard loss to a logistic regression on set means.

The summed logits of a set with ``k + 2`` members are ``W * sum(x) + (k + 2) * b``. With
``W' = (k + 2) W`` and ``b' = (k + 2) b`` this is a logistic regression on the set mean with the
pair class as target, so the benchmark solver fits it exactly.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from decodability.linear import LinearFitResult
from imbalance_benchmark.modeling.oko import build_class_index, sample_oko_sets

from intended.fit_lr import ArmData

from lora_ablation import init_seed

__all__ = ["draw_sets", "set_means", "to_example_head"]


def draw_sets(
    arm: ArmData, k: int, multiplier: int, shard: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Pair classes and member rows ``(sets, k + 2)`` of ``multiplier * N`` sets (Algorithm 1)."""
    rng = np.random.default_rng([init_seed(*shard), k])
    index = build_class_index(arm.y)
    n_sets = multiplier * len(arm.y)
    pair_classes, rows, _ = sample_oko_sets(index, len(arm.counts), n_sets, k, rng)
    return pair_classes, rows


def set_means(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Mean member feature per set, summed slot by slot to avoid a ``(sets, k + 2, dim)`` array."""
    total = np.zeros((len(rows), x.shape[1]))
    for members in rows.T:
        total += x[members]
    return total / rows.shape[1]


def to_example_head(fit: LinearFitResult, k: int) -> LinearFitResult:
    """The single-example classifier behind a fit on set means."""
    size = k + 2
    return replace(fit, coef=fit.coef / size, intercept=fit.intercept / size)

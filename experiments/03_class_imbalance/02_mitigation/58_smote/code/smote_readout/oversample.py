"""SMOTE (Chawla et al., 2002): every class filled up to the head count by interpolation.

Drawing and interpolation are separate, so a gap of zero turns the same draws into replication.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from sklearn.neighbors import NearestNeighbors

from intended.fit_lr import ArmData

from lora_ablation import init_seed

__all__ = ["Draws", "draw_synthetic", "oversample"]


class Draws(NamedTuple):
    """One entry per synthetic row: training rows of base and partner, and the gap in [0, 1)."""

    base: np.ndarray
    partner: np.ndarray
    gap: np.ndarray


def _draw_class(
    x: np.ndarray, amount: int, k: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Base and partner positions within one class of more than ``k`` rows.

    ``kneighbors`` without a query excludes each row itself, also among duplicates.
    """
    n = len(x)
    if k >= n:
        raise ValueError(f"k = {k} neighbours need more than the class's {n} rows")
    nearest = NearestNeighbors(n_neighbors=k).fit(x).kneighbors(return_distance=False)
    subset = rng.choice(n, amount % n, replace=False)
    base = np.concatenate([np.repeat(np.arange(n), amount // n), subset])
    return base, nearest[base, rng.integers(k, size=amount)]


def draw_synthetic(arm: ArmData, k: int, shard: tuple[int, int]) -> Draws:
    """Seeded draws that lift every class of one (split, draw) to the largest class count."""
    rng = np.random.default_rng([init_seed(*shard), k])
    missing = arm.counts.max() - arm.counts
    pairs: list[np.ndarray] = [np.empty((2, 0), dtype=np.int64)]
    for label in np.flatnonzero(missing):
        rows = np.flatnonzero(arm.y == label)
        pairs.append(rows[np.stack(_draw_class(arm.x[rows], missing[label], k, rng))])
    base, partner = np.concatenate(pairs, axis=1)
    return Draws(base, partner, rng.random(len(base)))


def oversample(arm: ArmData, draws: Draws) -> tuple[np.ndarray, np.ndarray]:
    """The real rows followed by one point on each drawn base-partner segment."""
    start = arm.x[draws.base]
    synthetic = start + draws.gap[:, None] * (arm.x[draws.partner] - start)
    return np.concatenate([arm.x, synthetic]), np.concatenate(
        [arm.y, arm.y[draws.base]]
    )

"""Effective rank and variance shares of the stored covariance spectra."""

from __future__ import annotations

from typing import Any

import numpy as np

from dimension import KEYS, spectrum_path

__all__ = ["summarize_spectrum"]

SHARES = (0.90, 0.95, 0.99)


def summarize_spectrum(config: dict[str, Any]) -> dict[str, Any]:
    """Effective ranks, components per variance share and the mean cumulative spectrum."""
    rows = []
    for key in KEYS:
        with np.load(spectrum_path(config, *key)) as stored:
            rows.append({field: stored[field] for field in stored.files})
    pooled_share = np.stack([np.cumsum(r["pooled"]) / r["pooled"].sum() for r in rows])
    within_share = np.concatenate(
        [np.cumsum(r["within"], 1) / r["within"].sum(1, keepdims=True) for r in rows]
    )

    def components(share: np.ndarray) -> dict[str, float]:
        """Mean number of components that reach each variance share."""
        return {f"{s:g}": float(((share < s).sum(1) + 1).mean()) for s in SHARES}

    ranks = np.array([float(r["pooled_rank"]) for r in rows])
    return {
        "pooled_rank": {"mean": ranks.mean(), "min": ranks.min(), "max": ranks.max()},
        "within_rank": float(np.mean([r["within_ranks"] for r in rows])),
        "pooled_components": components(pooled_share),
        "within_components": components(within_share),
        "pooled_cumulative": pooled_share.mean(0).tolist(),
        "unique_patients": np.mean([r["unique_patients"] for r in rows], 0).tolist(),
    }

"""Label-distribution-aware margin loss (Cao et al., NeurIPS 2019) on cosine scores."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["inverse_weights", "ldam_loss", "margins"]


def margins(counts: np.ndarray, max_m: float) -> torch.Tensor:
    """Per-class margin proportional to ``n_j^(-1/4)``; the rarest class gets ``max_m``."""
    relative = (counts.min() / counts) ** 0.25
    return torch.as_tensor(max_m * relative, dtype=torch.float32)


def inverse_weights(counts: np.ndarray) -> torch.Tensor:
    """Loss weights proportional to ``1 / n_j``; their scale cancels in the weighted mean."""
    return torch.as_tensor(counts.min() / counts, dtype=torch.float32)


def ldam_loss(
    cosine: torch.Tensor,
    y: torch.Tensor,
    delta: torch.Tensor,
    scale: float,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """CE on ``scale * (cos - delta_y)``, the margin only on the true class; weighted mean."""
    shift = F.one_hot(y, len(delta)) * delta
    return F.cross_entropy(scale * (cosine - shift), y, weight=weight)

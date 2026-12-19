"""Revised GCL: normalized, clipped cloud, first-stage mixup, and both training stages.

The arithmetic follows the exp-49 GCL diagnostic (``diagnostics/gcl``: ``screen.py`` recipe
``slow_matched_mix`` and ``evaluate.py`` / ``fidelity.py`` readout ``matched``) operation by
operation, including generator seeds and their order of use, so its six validation scores can be
reproduced before any test record is written.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as functional

from mitigation import gcl_constants
from mitigation.encoder import pool_tokens
from mitigation.images import normalize_batch
from mitigation.methods import CosineHead, gcl_delta, sample_weights
from mitigation.train.stage1_step import StepModel
from mitigation.train.stage2 import _train_embeddings_head

from efficient_lora import Recipe, seeds
from efficient_lora.training.encoder import GradientProbe
from efficient_lora.training.recipe import Loop, make_optimizer, train_segments

from gcl_bracs import (
    ADAPTER_LR,
    HEAD_LR,
    MAX_STEPS,
    MIX_SEED_BASE,
    SCALE,
    STAGE1_SIGMA,
    STAGE2_SIGMA,
    STEPS,
    Run,
)

__all__ = [
    "Mixup",
    "Stage1",
    "clouded_logits",
    "mix",
    "multiplier",
    "train_stage1",
    "train_stage2",
]


def multiplier(gaps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Matched noise multiplier 3 * sigma * max gap: zero when every class has the same count."""
    return 3 * sigma * gaps.max()


def clouded_logits(
    cosine: torch.Tensor,
    gaps: torch.Tensor,
    generator: torch.Generator,
    sigma: float,
) -> torch.Tensor:
    """Scaled cosine minus the paper's cloud: gaps normalized by their maximum, N(0, 1/9) noise clipped to [-1, 1]."""
    noise = torch.randn(cosine.shape, device=cosine.device, generator=generator)
    span = gaps.max()
    normalized = gaps / torch.where(span > 0, span, 1.0)
    return SCALE * (
        cosine - multiplier(gaps, sigma) * normalized * (noise / 3).clamp(-1, 1).abs()
    )


class Mixup(NamedTuple):
    """Independent generators of the partner permutation and the Beta(1, 1) coefficient."""

    partners: torch.Generator
    coefficients: np.random.Generator


def mix(
    batch: torch.Tensor, labels: torch.Tensor, num_classes: int, mixup: Mixup
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix each image with a permuted partner and its one-hot target with the same coefficient."""
    order = torch.randperm(len(labels), generator=mixup.partners)
    fraction = float(mixup.coefficients.beta(1, 1))
    batch = fraction * batch + (1 - fraction) * batch[order]
    targets = functional.one_hot(labels, num_classes).float()
    return batch, fraction * targets + (1 - fraction) * targets[order]


class Stage1(NamedTuple):
    """Per-update losses and the gradient probe of one representation fit."""

    losses: list[float]
    probe: GradientProbe


def _stage1_loss(
    model: StepModel, counts: np.ndarray, draw: int, losses: list[float]
) -> Callable[[torch.Tensor], torch.Tensor]:
    device = model.images.device
    gaps = torch.as_tensor(gcl_delta(counts), device=device, dtype=torch.float32)
    clouds = torch.Generator(device=device).manual_seed(draw)
    mixup = Mixup(
        torch.Generator().manual_seed(MIX_SEED_BASE + draw),
        np.random.default_rng(MIX_SEED_BASE + draw),
    )

    def loss(index: torch.Tensor) -> torch.Tensor:
        """One cloud draw per mixed example, BF16 forward."""
        labels = model.y_t[index]
        batch = normalize_batch(model.images[index], model.mean, model.std)
        batch, targets = mix(batch, labels, len(counts), mixup)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            cosine = model.head(pool_tokens(model.encoder(batch)))
            value = functional.cross_entropy(
                clouded_logits(cosine, gaps, clouds, STAGE1_SIGMA), targets
            )
        losses.append(float(value.detach()))
        return value

    return loss


def train_stage1(
    model: StepModel, counts: np.ndarray, run: Run, export: Callable[[int], None]
) -> Stage1:
    """25 updates of the 600-step cosine schedule, empirical sampling; ``export`` runs after the last."""
    recipe = Recipe("gcl", "random", ADAPTER_LR, HEAD_LR)
    optimizer, scheduler = make_optimizer(model.encoder, model.head, recipe, MAX_STEPS)
    probe = GradientProbe(model.encoder, optimizer)
    weights = sample_weights(model.y_t.cpu().numpy(), len(counts), "power")
    sampler = torch.Generator().manual_seed(run.draw)
    loop = Loop(weights, optimizer, scheduler, sampler)
    torch.manual_seed(seeds(run.split, run.draw).head)
    losses: list[float] = []
    train_segments([STEPS], _stage1_loss(model, counts, run.draw, losses), loop, export)
    if not probe.active or probe.active[-1] != probe.tensors:
        raise RuntimeError(f"LoRA tensors without gradient: {probe.active[-1:]}")
    return Stage1(losses, probe)


def train_stage2(
    embeddings: torch.Tensor,
    rows: tuple[np.ndarray, np.ndarray],
    config: dict[str, Any],
    run: Run,
) -> CosineHead:
    """New cosine head on frozen features: authors' CBEN sampler and the weaker cloud, on CPU."""
    train_y, counts = rows
    _, lower, span = gcl_constants(config)
    torch.manual_seed(1000 * run.split + run.draw)
    features = embeddings.float()
    targets = torch.from_numpy(train_y)
    gaps = gcl_delta(counts)
    weights = sample_weights(train_y, len(gaps), "gcl", delta=gaps, a=lower, b=span)
    head = CosineHead(features.shape[1], len(gaps))
    generator = torch.Generator().manual_seed(run.draw)
    delta = torch.as_tensor(gaps, dtype=torch.float32)

    def loss(index: torch.Tensor) -> torch.Tensor:
        """Cloud and row sampler share one generator, as in the diagnostic readout."""
        logits = clouded_logits(head(features[index]), delta, generator, STAGE2_SIGMA)
        return functional.cross_entropy(logits, targets[index])

    _train_embeddings_head(weights, head, loss, config, generator)
    return head

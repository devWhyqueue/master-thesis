"""Run specification, head initialization, optimizer groups and the segmented cosine trajectory.

The cosine schedule always spans the run's ``max_steps`` (exp-52: ``MAX_STEPS``); a run that stops
at an earlier checkpoint follows the same trajectory up to it, because every segment continues the
same optimizer, scheduler and row-sampler state.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn

from mitigation import TrainHParams
from mitigation.train.loop import run_training_steps

from intended.fit_lr import LAMBDA_NAME, PATH_NAME
from intended.lam import load_path

from efficient_lora import (
    BATCH_SIZE,
    MAX_STEPS,
    RECIPES,
    WEIGHT_DECAY,
    Recipe,
    frozen_dir,
    seeds,
)

__all__ = ["Loop", "RunSpec", "build_head", "make_optimizer", "train_segments"]


class RunSpec(NamedTuple):
    """One run: where, which recipe, where to stop, which steps to export, and the schedule length."""

    split: int
    draw: int
    arm: str
    recipe: str
    stop: int
    save_steps: tuple[int, ...]
    max_steps: int = MAX_STEPS


class Loop(NamedTuple):
    """Row-sampler weights, optimizer, scheduler and sampler generator of one trajectory."""

    weights: np.ndarray
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    generator: torch.Generator


def build_head(
    config: dict[str, Any], spec: RunSpec, dim: int, num_classes: int
) -> nn.Linear:
    """Seeded linear head; recipe B overwrites it with exp-49's frozen CE MLR at its selected lambda."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seeds(spec.split, spec.draw).head)
        head = nn.Linear(dim, num_classes)
    if RECIPES[spec.recipe].head_init == "frozen_ce":
        source = frozen_dir(config, spec.split, spec.arm, "ce", None, spec.draw)
        selected = json.loads((source / LAMBDA_NAME).read_text(encoding="utf-8"))
        fit = load_path(source / PATH_NAME)[int(selected["selected_index"])]
        with torch.no_grad():
            head.weight.copy_(torch.as_tensor(fit.coef, dtype=torch.float32))
            head.bias.copy_(torch.as_tensor(fit.intercept, dtype=torch.float32))
    return head


def make_optimizer(
    encoder: nn.Module, head: nn.Module, recipe: Recipe, max_steps: int = MAX_STEPS
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW with separate adapter/head learning rates and a cosine schedule over ``max_steps``."""
    adapters = [p for p in encoder.parameters() if p.requires_grad]
    groups = [
        {"params": adapters, "lr": recipe.adapter_lr},
        {"params": list(head.parameters()), "lr": recipe.head_lr},
    ]
    fused = adapters[0].device.type == "cuda"
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY, fused=fused)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    return optimizer, scheduler


def train_segments(
    stops: Sequence[int],
    step_fn: Callable[[torch.Tensor], torch.Tensor],
    loop: Loop,
    on_checkpoint: Callable[[int], None],
) -> float:
    """Advance one trajectory through ascending ``stops``, calling back at each; returns training seconds."""
    done, seconds = 0, 0.0
    for stop in stops:
        start = time.perf_counter()
        hparams = TrainHParams(BATCH_SIZE, stop - done, 0.0, WEIGHT_DECAY)
        run_training_steps(
            loop.weights,
            hparams,
            loop.optimizer,
            loop.scheduler,
            loop.generator,
            step_fn,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        done = stop
        on_checkpoint(stop)
    return seconds

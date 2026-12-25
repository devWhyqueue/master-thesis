"""Two-stage LDAM-DRW training of one cosine head, and its learning-rate selection."""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)

from intended.fit_lr import ArmData, _Context

from lora_ablation import init_seed
from lora_ablation.heads import make_optimizer

from mitigation import TrainHParams, train_hparams
from mitigation.methods import CosineHead, sample_weights
from mitigation.train import head_logits
from mitigation.train.loop import run_training_steps

from ldam_readout import SCALE
from ldam_readout.loss import inverse_weights, ldam_loss, margins

__all__ = ["Knobs", "Recipe", "new_head", "select_lr", "train_head"]


class Knobs(NamedTuple):
    """Largest margin, share of updates before reweighting (1: never), update-budget factor."""

    max_m: float
    start: float
    factor: int = 1


class Recipe(NamedTuple):
    """Optimizer settings of the whole run, largest margin and reweighting start of one head."""

    hparams: TrainHParams
    max_m: float
    start: float


def new_head(dim: int, num_classes: int, seed: int) -> CosineHead:
    """A fresh cosine head from an isolated CPU random state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return CosineHead(dim, num_classes)


def _batch_loss(
    head: CosineHead,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weight: torch.Tensor | None,
    rows: torch.Tensor,
) -> torch.Tensor:
    x, y, delta = data
    return ldam_loss(head(x[rows]), y[rows], delta, SCALE, weight)


def train_head(arm: ArmData, recipe: Recipe, seeds: tuple[int, int]) -> CosineHead:
    """Unweighted LDAM up to the start, then weighted by 1/n_y; seeds are (sampling, head)."""
    hparams = recipe.hparams
    head = new_head(arm.x.shape[1], len(arm.counts), seeds[1])
    optimizer, scheduler = make_optimizer(head, hparams)
    generator = torch.Generator().manual_seed(seeds[0])
    rows = sample_weights(arm.y, len(arm.counts), "power")
    features, targets = torch.from_numpy(arm.x).float(), torch.from_numpy(arm.y)
    data = (features, targets, margins(arm.counts, recipe.max_m))
    before = round(recipe.start * hparams.steps)
    stages = ((before, None), (hparams.steps - before, inverse_weights(arm.counts)))
    for steps, weight in stages:
        stage, loss = (
            hparams._replace(steps=steps),
            partial(_batch_loss, head, data, weight),
        )
        run_training_steps(rows, stage, optimizer, scheduler, generator, loss)
    return head


def select_lr(
    ctx: _Context, arm: ArmData, val_x: torch.Tensor, knobs: Knobs
) -> tuple[CosineHead, dict[str, Any]]:
    """The head of the validation-best learning rate (ties: smaller), with its record.

    Micro-batches are off: they would normalize the class weights per chunk, not per batch.
    """
    base = train_hparams(ctx.config, "stage1")
    base = base._replace(micro_batch=None, steps=knobs.factor * base.steps)
    cases = ctx.evals.val_id["case_id"].astype(str).to_numpy()
    seeds = (ctx.draw, init_seed(ctx.split, ctx.draw))
    heads, scores = [], []
    for lr in ctx.config["ldam"]["lr"]:
        recipe = Recipe(base._replace(lr=lr), knobs.max_m, knobs.start)
        heads.append(train_head(arm, recipe, seeds))
        predictions = head_logits(heads[-1], val_x, SCALE).argmax(1)
        score = _macro_recall_mean(ctx.evals.val_y, predictions, cases)
        scores.append(100.0 * float(score))
    best = scores.index(max(scores))
    return heads[best], {
        "max_m": knobs.max_m,
        "start": knobs.start,
        "steps": base.steps,
        "selected_lr": ctx.config["ldam"]["lr"][best],
        "validation_ba": scores[best],
        "val_scores": scores,
    }

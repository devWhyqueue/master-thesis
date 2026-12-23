"""Train CUDA and unaugmented CE heads with one, two or four times the exp-49 update budget."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import write_json

from controls import embed, protocol
from intended.cuda import _loss_fn, hardware, hparams
from intended.cuda.curriculum import Curriculum
from intended.cuda.select import lock_path
from intended.frozen_sgd import arm_task, draw_context
from lora_ablation import init_seed
from lora_ablation.frozen_cuda import CudaTask, _new_head
from lora_ablation.heads import make_optimizer
from mitigation import TrainHParams, cuda_constants
from mitigation.data import eval_arm
from mitigation.methods import sample_weights
from mitigation.train.loop import run_training_steps

FACTORS = (1, 2, 4)
DRAWS = {"bracs": (0, 1, 2, 3, 4), "tcga_ut": (1, 2)}
POINTS = 10
LOGGER = logging.getLogger(__name__)


class Rows(NamedTuple):
    """Unaugmented training features and the locked validation partition."""

    train: torch.Tensor
    train_y: torch.Tensor
    validation: torch.Tensor
    validation_y: np.ndarray
    cases: np.ndarray


class Monitor:
    """Wrap a step loss and score the head at regular intervals without using random numbers."""

    def __init__(
        self,
        loss: Callable[[torch.Tensor], torch.Tensor],
        score: Callable[[], dict[str, float]],
        rows: int,
    ) -> None:
        self._loss, self._score = loss, score
        self._interval = rows // POINTS
        self._seen, self._sum = 0, 0.0
        self.curve: list[dict[str, float]] = []

    def record(self) -> None:
        """Append the current scores and the mean step loss since the previous point."""
        step_loss = float(self._sum) / self._interval
        self.curve.append({**self._score(), "step_loss": step_loss})
        self._sum = 0.0
        LOGGER.info("Rows %d: %s", self._seen, self.curve[-1])

    def __call__(self, index: torch.Tensor) -> torch.Tensor:
        """Score before the first batch of a new interval, then forward the step."""
        if self._seen and self._seen % self._interval == 0:
            self.record()
        value = self._loss(index)
        self._sum += value.detach().float() * len(index)
        self._seen += len(index)
        return value


def plan(dataset: str) -> list[tuple[int, int, int]]:
    """Array index -> (update factor, split, draw)."""
    return [(f, s, d) for f, s, d in product(FACTORS, range(3), DRAWS[dataset])]


@torch.no_grad()
def score(head: torch.nn.Module, rows: Rows) -> dict[str, float]:
    """Mean training loss without augmentation and validation patient-macro BA in percent."""
    losses = [
        torch.nn.functional.cross_entropy(head(x.float()), y, reduction="sum")
        for x, y in zip(rows.train.split(8192), rows.train_y.split(8192), strict=True)
    ]
    logits = torch.cat([head(x.float()) for x in rows.validation.split(8192)])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite validation scores")
    predictions = logits.argmax(1).cpu().numpy()
    accuracy = _macro_recall_mean(rows.validation_y, predictions, rows.cases)
    train_loss = float(torch.stack(losses).sum()) / len(rows.train_y)
    return {"train_loss": train_loss, "validation": 100 * float(accuracy)}


def _train(
    task: CudaTask,
    rows: Rows,
    recipe: TrainHParams,
    seeds: tuple[int, int],
    make_loss: Callable[[torch.nn.Module], Callable[[torch.Tensor], torch.Tensor]],
) -> list[dict[str, float]]:
    classes = task.arm.num_classes
    head = _new_head(rows.train.shape[1], classes, seeds[1]).to(rows.train.device)
    optimizer, scheduler = make_optimizer(head, recipe)
    monitor = Monitor(
        make_loss(head), lambda: score(head, rows), recipe.steps * recipe.batch_size
    )
    weights = sample_weights(task.arm.y, classes, "power", 0.0)
    sampler = torch.Generator().manual_seed(seeds[0])
    run_training_steps(weights, recipe, optimizer, scheduler, sampler, monitor)
    monitor.record()
    return monitor.curve


def _ce_loss(
    head: torch.nn.Module, rows: Rows
) -> Callable[[torch.Tensor], torch.Tensor]:
    def loss(index: torch.Tensor) -> torch.Tensor:
        """Cross-entropy on fixed features with the CUDA forward precision."""
        index = index.to(rows.train.device)
        with torch.autocast(rows.train.device.type, dtype=torch.bfloat16):
            return torch.nn.functional.cross_entropy(
                head(rows.train[index]), rows.train_y[index]
            )

    return loss


def _fit_both(
    config: dict, context: dict, task: CudaTask, knobs: dict[str, float]
) -> dict:
    split, draw = context["where"]
    device, shard = context["device"], context["shard"]
    rows = Rows(
        embed(task.encoder, task.data_config, task.images),
        torch.from_numpy(task.arm.y).to(device),
        context["features"][0],
        eval_arm(shard.val_df, shard.classes)[1],
        shard.val_df["case_id"].astype(str).to_numpy(),
    )
    recipe = hparams(config, knobs["lr"])
    settings = {
        "cuda": cuda_constants(config),
        "interval": -(-len(task.arm.y) // recipe.batch_size),
        "batch_size": recipe.batch_size,
    }
    curriculum = Curriculum(task, settings, device)
    seeds = (draw, init_seed(split, draw))
    return {
        "steps": recipe.steps,
        "ce": _train(task, rows, recipe, seeds, lambda head: _ce_loss(head, rows)),
        "cuda": _train(
            task,
            rows,
            recipe,
            seeds,
            lambda head: _loss_fn(task, head, curriculum, knobs["p"], draw),
        ),
        "curriculum": curriculum.summary(),
        "hardware": hardware(device),
    }


def _run(output: Path, dataset: str, index: int, steps: int | None) -> None:
    factor, split, draw = plan(dataset)[index]
    target = output / f"cuda-{dataset}-{split}-{draw}-x{factor}.json"
    if target.is_file():
        return
    config = protocol(dataset)
    lock = json.loads(lock_path(config).read_text(encoding="utf-8"))
    knobs = lock["selection"]["r100"][f"{split}-{draw}"]
    recipe = config["mitigation"]["train"]["stage1"]
    recipe["steps"] = factor * (steps or recipe["steps"])
    context = draw_context(config, split, draw)
    task, _ = arm_task(config, context, "r100")
    result = _fit_both(config, context, task, knobs)
    where = {"dataset": dataset, "split": split, "draw": draw, "factor": factor}
    write_json(target, {**where, "locked": knobs, **result})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=list(DRAWS))
    parser.add_argument("index", type=int)
    parser.add_argument("--steps", type=int, help="base budget of a smoke test")
    args = parser.parse_args()
    _run(args.output, args.dataset, args.index, args.steps)

"""Corrected frozen-encoder CUDA (protocol cuda-v2) and its matched AdamW CE control.

The curriculum follows the paper and the authors' code (see ``curriculum``). The learning rate
and augmentation probability are selected jointly on validation. Every training image still
passes through the frozen encoder at every step (exp-40's full-image forward path). Exp-45's
records stay untouched; this stage writes under ``<outputs>/cuda_v2``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from imbalance_benchmark.common import RUN_RECORD_NAME, write_json

from sites import allocation_dir

from mitigation import TrainHParams, cuda_constants, train_hparams
from mitigation.encoder import pool_tokens
from mitigation.images import normalize_batch
from mitigation.methods import sample_weights
from mitigation.train.loop import run_training_steps

from lora_ablation import CUDA_MICRO_BATCH
from lora_ablation import frozen_cuda
from lora_ablation.frozen_cuda import CudaTask
from lora_ablation.heads import freeze_encoder, make_optimizer

from intended import ARMS
from intended.cuda.curriculum import Curriculum

__all__ = [
    "EXTENSION_RATES",
    "N_EXTENSION_TASKS",
    "N_TASKS",
    "PROBABILITIES",
    "PROTOCOL",
    "RATES",
    "SIDECAR_NAME",
    "arm_rates",
    "candidate_dir",
    "extension_jobs",
    "hardware",
    "hparams",
    "is_complete",
    "matched_dir",
    "read_sidecar",
    "task_jobs",
    "train_cuda",
    "train_matched_ce",
    "write_sidecar",
]

PROTOCOL = "cuda-v2"
RATES = (0.0001, 0.0003, 0.001, 0.003)
PROBABILITIES = (0.25, 0.5, 1.0)
SIDECAR_NAME = "cuda.json"
N_TASKS = len(ARMS) * 30 * len(RATES)
EXTENSION_RATES: dict[str, tuple[float, ...]] = {"r1": (3e-5,)}
N_EXTENSION_TASKS = 30 * sum(len(rates) for rates in EXTENSION_RATES.values())


def arm_rates(arm: str) -> tuple[float, ...]:
    """Searched rates, ascending; r1 adds one rate below its edge (1e-4 won 24/30 shards)."""
    return (*EXTENSION_RATES.get(arm, ()), *RATES)


def candidate_dir(
    paths: dict[str, Path], arm: str, rate: float, p: float, draw: int
) -> Path:
    """One (arm, learning rate, probability, draw) CUDA run directory."""
    return allocation_dir(paths, f"{arm}_cuda_lr{rate:g}_p{p:g}", draw)


def matched_dir(paths: dict[str, Path], arm: str, draw: int) -> Path:
    """The matched AdamW CE run of one (arm, draw), at the selected CUDA rate."""
    return allocation_dir(paths, f"{arm}_ce_matched", draw)


def is_complete(directory: Path) -> bool:
    """A run is complete once its record, arrays and sidecar exist."""
    names = (RUN_RECORD_NAME, "eval_arrays.npz", SIDECAR_NAME)
    return all((directory / name).is_file() for name in names)


def task_jobs(task: int) -> tuple[str, int, int, float]:
    """Array index -> (arm, split, draw, rate); the task fits all three probabilities."""
    if not 0 <= task < N_TASKS:
        raise ValueError(f"task index {task} outside 0..{N_TASKS - 1}")
    arm_index, rest = divmod(task, N_TASKS // len(ARMS))
    shard, rate_index = divmod(rest, len(RATES))
    split, draw = divmod(shard, 10)
    return ARMS[arm_index], split, draw, RATES[rate_index]


def extension_jobs(task: int) -> tuple[str, int, int, float]:
    """Extension array index -> (arm, split, draw, rate), shards within each extra rate."""
    if not 0 <= task < N_EXTENSION_TASKS:
        raise ValueError(f"task index {task} outside 0..{N_EXTENSION_TASKS - 1}")
    jobs = [(arm, rate) for arm, rates in EXTENSION_RATES.items() for rate in rates]
    job, shard = divmod(task, 30)
    split, draw = divmod(shard, 10)
    arm, rate = jobs[job]
    return arm, split, draw, rate


def hparams(config: dict[str, Any], rate: float) -> TrainHParams:
    """Exp-45's stage-one recipe at learning rate ``rate`` with its 64-row micro-batches."""
    return train_hparams(config, "stage1")._replace(
        lr=rate, micro_batch=CUDA_MICRO_BATCH
    )


def _loss_fn(
    task: CudaTask, head: torch.nn.Module, curriculum: Curriculum, p: float, seed: int
):
    device = curriculum.device
    generator = torch.Generator(device=device).manual_seed(seed)
    mean, std = task.data_config["mean"], task.data_config["std"]

    def loss(idx: torch.Tensor) -> torch.Tensor:
        """Full-image forward of one micro-batch after the curriculum augments it."""
        idx = idx.to(device)
        raw = curriculum.augment_batch(idx, head, p, generator)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            features = pool_tokens(task.encoder(normalize_batch(raw, mean, std)))
            return F.cross_entropy(head(features), curriculum.labels[idx])

    return loss


def train_cuda(
    config: dict[str, Any],
    device: torch.device,
    task: CudaTask,
    knobs: tuple[float, float],
    seeds: tuple[int, int],
) -> tuple[torch.nn.Module, Curriculum]:
    """One corrected CUDA head at ``knobs`` = (learning rate, probability); seeds as exp-45."""
    freeze_encoder(task.encoder)
    recipe = hparams(config, knobs[0])
    settings = {
        "cuda": cuda_constants(config),
        "interval": -(-int(task.arm.counts.sum()) // recipe.batch_size),
        "batch_size": recipe.batch_size,
    }
    width = 2 * int(getattr(task.encoder, "embed_dim"))
    head = frozen_cuda._new_head(width, task.arm.num_classes, seeds[1]).to(device)
    optimizer, scheduler = make_optimizer(head, recipe)
    curriculum = Curriculum(task, settings, device)
    weights = sample_weights(task.arm.y, task.arm.num_classes, "power", 0.0)
    sampler = torch.Generator().manual_seed(seeds[0])
    loss = _loss_fn(task, head, curriculum, knobs[1], seeds[0])
    run_training_steps(weights, recipe, optimizer, scheduler, sampler, loss)
    return head, curriculum


def train_matched_ce(
    config: dict[str, Any],
    device: torch.device,
    task: CudaTask,
    rate: float,
    seeds: tuple[int, int],
) -> torch.nn.Module:
    """Exp-45's unaugmented CE path at the selected CUDA learning rate."""
    matched = copy.deepcopy(config)
    matched["mitigation"]["train"]["stage1"]["lr"] = rate
    return frozen_cuda.run_frozen_cuda(matched, device, task, 0.0, seeds, method="ce")


def write_sidecar(directory: Path, payload: dict[str, Any]) -> None:
    """Settings, hardware and curriculum record of one run; written last as completion marker."""
    write_json(directory / SIDECAR_NAME, {"protocol": PROTOCOL, **payload})


def read_sidecar(directory: Path) -> dict[str, Any]:
    """One run's sidecar."""
    return json.loads((directory / SIDECAR_NAME).read_text(encoding="utf-8"))


def hardware(device: torch.device) -> dict[str, Any]:
    """GPU model and peak memory of the current run."""
    if device.type != "cuda":
        return {"device": device.type}
    return {
        "device": torch.cuda.get_device_name(device),
        "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 2**20,
    }

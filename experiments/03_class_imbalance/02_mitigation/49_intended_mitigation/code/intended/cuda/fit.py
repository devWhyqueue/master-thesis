"""SLURM-task drivers of the corrected CUDA grid and of the matched AdamW CE control.

A CUDA task is one (arm, split, draw, learning rate) and fits the three probabilities with one
encoder load and one image decode. A matched task is one (split, draw) and fits CE at the locked
rate of each arm. Completed runs are skipped, so every task resumes after a failure.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

from lora_ablation import CUDA_MICRO_BATCH, init_seed
from lora_ablation.frozen_cuda import CudaTask
from lora_ablation.heads import encoder_fingerprint
from lora_ablation.resume import measure

from mitigation import cuda_constants, train_hparams

from intended import ARMS, REPORT_DIR, cuda_paths
from intended.cuda import (
    PROBABILITIES,
    candidate_dir,
    extension_jobs,
    hardware,
    is_complete,
    matched_dir,
    read_sidecar,
    task_jobs,
    train_cuda,
    train_matched_ce,
    write_sidecar,
)
from intended.cuda.select import load_selection
from intended.frozen_sgd import arm_task, draw_context, record_run

logger = logging.getLogger(__name__)

__all__ = ["fit_cuda_task", "fit_matched_shard"]

Run = tuple[CudaTask, dict[str, Any], dict[str, Any]]


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    gamma, base, max_strength = cuda_constants(config)
    recipe = train_hparams(config, "stage1")
    return {
        "steps": recipe.steps,
        "batch_size": recipe.batch_size,
        "micro_batch": CUDA_MICRO_BATCH,
        "weight_decay": recipe.weight_decay,
        "gamma": gamma,
        "check_base": base,
        "max_strength": max_strength,
    }


def _check_exposure(config: dict[str, Any], seen: list[int]) -> None:
    recipe = train_hparams(config, "stage1")
    if sum(seen) != recipe.steps * recipe.batch_size:
        raise ValueError(
            f"trained on {sum(seen)} rows, not {recipe.steps} full batches"
        )


def _fit(
    config: dict[str, Any], context: dict[str, Any], run: Run, out_dir: Path
) -> None:
    """Train one head, record val/test predictions, then write the sidecar."""
    task, meta, where = run
    device, seeds = context["device"], tuple(where["seeds"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    extra: dict[str, Any] = {}
    with measure() as resources:
        if where["method"] == "cuda":
            head, curriculum = train_cuda(
                config, device, task, (where["lr"], where["p"]), seeds
            )
            extra["curriculum"] = curriculum.summary()
            _check_exposure(config, extra["curriculum"]["seen"])
        else:
            head = train_matched_ce(config, device, task, where["lr"], seeds)
        job = (where["arm"], where["method"], where["p"] or None)
        record_run(context["shard"], out_dir, (job, meta, head), context["features"])
    payload = {**_settings(config), **where, **extra, "resources": resources}
    write_sidecar(out_dir, {**payload, "hardware": hardware(device)})
    logger.info("cuda-v2 %s done", {k: where[k] for k in ("arm", "method", "lr", "p")})


def _where(
    arm: str, shard: tuple[int, int], knobs: tuple[float, float], method: str
) -> dict[str, Any]:
    split, draw = shard
    seeds = [draw, init_seed(split, draw)]
    return {
        "arm": arm,
        "split": split,
        "draw": draw,
        "lr": knobs[0],
        "p": knobs[1],
        "method": method,
        "seeds": seeds,
    }


def fit_cuda_task(
    config: dict[str, Any], task_index: int, extension: bool = False
) -> None:
    """Fit every pending probability of one base- or extension-grid (arm, split, draw, rate)."""
    jobs = extension_jobs if extension else task_jobs
    arm, split, draw, rate = jobs(task_index)
    paths = cuda_paths(config)[split]
    dirs = {p: candidate_dir(paths, arm, rate, p, draw) for p in PROBABILITIES}
    pending = [p for p, directory in dirs.items() if not is_complete(directory)]
    if not pending:
        return
    context = draw_context(config, split, draw)
    before = encoder_fingerprint(context["encoder"])
    task, meta = arm_task(config, context, arm)
    for p in pending:
        where = _where(arm, (split, draw), (rate, p), "cuda")
        _fit(config, context, (task, meta, where), dirs[p])
    if encoder_fingerprint(context["encoder"]) != before:
        raise ValueError("frozen encoder changed during CUDA training")


def _stale(directory: Path, rate: float) -> bool:
    """Missing, or fitted at a rate the lock no longer selects; a superseded run is kept aside."""
    if not is_complete(directory):
        return True
    old = float(read_sidecar(directory)["lr"])
    if old == rate:
        return False
    directory.rename(directory.with_name(f"{directory.name}_superseded_lr{old:g}"))
    return True


def fit_matched_shard(
    config: dict[str, Any], split: int, draw: int, report_dir: Path = REPORT_DIR
) -> None:
    """Fit unaugmented AdamW CE at each arm's locked CUDA rate for one (split, draw)."""
    selection = load_selection(config, report_dir)
    paths = cuda_paths(config)[split]
    pending = [
        arm
        for arm in ARMS
        if _stale(matched_dir(paths, arm, draw), selection[arm][(split, draw)][0])
    ]
    if not pending:
        return
    context = draw_context(config, split, draw)
    before = encoder_fingerprint(context["encoder"])
    for arm in pending:
        rate = selection[arm][(split, draw)][0]
        task, meta = arm_task(config, context, arm)
        where = _where(arm, (split, draw), (rate, 0.0), "ce")
        _fit(config, context, (task, meta, where), matched_dir(paths, arm, draw))
    if encoder_fingerprint(context["encoder"]) != before:
        raise ValueError("frozen encoder changed during matched CE training")

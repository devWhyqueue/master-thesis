"""Compare two fixed GCL adaptation schedules on TCGA-UT training and validation rows."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import REPO_ROOT, write_json

from analyze.paths import run_dir
from analyze.select import _validation_ba
from efficient_lora import Recipe, seeds
from efficient_lora.training.encoder import GradientProbe, frozen_digest, seeded_encoder
from efficient_lora.training.recipe import Loop, make_optimizer, train_segments
from evaluate import Allocation, _check_rows, _context, _paper_head
from intended import lora_dirs, lr_paths, validate_protocol
from mitigation import gcl_constants
from mitigation.data import eval_arm, load_shard, train_arm
from mitigation.images import decode_images, decode_transform
from mitigation.methods import CosineHead, sample_weights
from mitigation.train import (
    Stage1Artifacts,
    forward_embeddings,
    head_logits,
    stream_embeddings,
)
from mitigation.train.stage1_step import StepModel
from prevalence import patients_per_class
from screen import Trial, _training_step


class Schedule(NamedTuple):
    """Stop along a cosine schedule and the initial adapter learning rate."""

    steps: int
    horizon: int
    rate: float


SCHEDULES = {"bracs": Schedule(25, 600, 1e-5), "tcga": Schedule(150, 1200, 1e-4)}
SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.05)
CRT = (
    REPO_ROOT
    / "experiments/03_class_imbalance/02_mitigation/54_lora_crt_tcga_ut/outputs/tcga_ut/records"
)


def _references(data: Allocation) -> dict[str, float]:
    split, draw, arm = data.trial[:3]
    config = data.config
    original = lora_dirs(config)[split]
    frozen = lr_paths(config)[split]
    scales = config["sources"]["mitigation_grid"][arm]["stage2"]["gcl2"]
    powers = config["mitigation"]["grid"][arm]["lr"]["bs"]
    scores = {
        f"original_{s}": 100 * _validation_ba(run_dir(original, arm, "gcl2", s, draw))
        for s in scales
    }
    crt = CRT / f"split={split}" / "results" / f"{arm}_lora" / f"draw_{draw}"
    return {
        "original": max(scores.values()),
        "bs": 100
        * max(_validation_ba(run_dir(frozen, arm, "bs", p, draw)) for p in powers),
        "crt": 100 * _validation_ba(crt),
        **scores,
    }


def _model(data: Allocation) -> tuple[StepModel, list[str], dict]:
    config, trial = data.config, data.trial
    shard = load_shard(config, trial.split)
    paths, labels, counts = train_arm(
        shard, trial.split, trial.draw, patients_per_class(config), trial.arm
    )
    validation, val_y = eval_arm(shard.val_df, shard.classes)
    _check_rows(data.cached, labels, val_y, counts)
    if not np.array_equal(
        data.val_cases, shard.val_df["case_id"].astype(str).to_numpy()
    ):
        raise ValueError("Validation patients differ from the cache")
    seed = seeds(trial.split, trial.draw)
    device = torch.device("cuda")
    encoder, transform, width = seeded_encoder(config, device, seed.adapter)
    torch.manual_seed(seed.head)
    head = CosineHead(width, len(counts)).to(device)
    images = decode_images(paths, decode_transform(transform)).to(device)
    model = StepModel(
        encoder,
        head,
        images,
        torch.from_numpy(labels).to(device),
        tuple(transform["mean"]),
        tuple(transform["std"]),
    )
    return model, validation, transform


def _adapt(model: StepModel, data: Allocation, schedule: Schedule) -> None:
    trial, counts = data.trial, data.cached.counts
    digest = frozen_digest(model.encoder)
    recipe = Recipe(trial.recipe, "random", schedule.rate, 1e-4)
    optimizer, scheduler = make_optimizer(
        model.encoder, model.head, recipe, schedule.horizon
    )
    probe = GradientProbe(model.encoder, optimizer)
    weights = sample_weights(data.cached.train_y, len(counts), "power")
    loop = Loop(
        weights, optimizer, scheduler, torch.Generator().manual_seed(trial.draw)
    )
    torch.manual_seed(seeds(trial.split, trial.draw).head)
    loss = _training_step(model, counts, trial)
    train_segments([schedule.steps], loss, loop, lambda _: None)
    if probe.active[-1] != probe.tensors or frozen_digest(model.encoder) != digest:
        raise RuntimeError("LoRA gradient or frozen weight check failed")


def _features(data: Allocation, mode: str) -> Stage1Artifacts:
    if mode == "frozen":
        return data.cached
    if mode == "ce150":
        return _ce_checkpoint(data)
    schedule = SCHEDULES[mode]
    model, validation, transform = _model(data)
    _adapt(model, data, schedule)
    logging.info(
        "Extracting training and validation features after %d updates", schedule.steps
    )
    context = (model.mean, model.std, model.images.device)
    train = forward_embeddings(model.encoder, model.images, *context)
    val = stream_embeddings(
        model.encoder, validation, decode_transform(transform), *context
    )
    if not torch.isfinite(train).all() or not torch.isfinite(val).all():
        raise ValueError("Nonfinite embeddings")
    return replace(data.cached, train_embeddings=train, val_embeddings=val)


def _ce_checkpoint(data: Allocation) -> Stage1Artifacts:
    split, draw, arm = data.trial[:3]
    root = CRT.parent / "lora" / f"split={split}" / f"{arm}_A" / f"draw_{draw}"
    source = torch.load(
        root / "ckpt_150.pt", weights_only=False, mmap=True, map_location="cpu"
    )
    _check_rows(data.cached, source["train_y"], source["val_y"], source["counts"])
    if source["step"] != 150:
        raise ValueError("Unexpected CE checkpoint")
    return replace(
        data.cached,
        train_embeddings=source["train_embeddings"],
        val_embeddings=source["val_embeddings"],
    )


def _score(data: Allocation, features: Stage1Artifacts, sigma: float) -> float:
    _, lower, span = gcl_constants(data.config)
    torch.manual_seed(data.seed)
    head = _paper_head(data, features, sampler=(lower, span), raw_sigma=sigma)
    logits = head_logits(head, features.val_embeddings, 30)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite validation logits")
    return 100 * _macro_recall_mean(features.val_y, logits.argmax(1), data.val_cases)


def _run(output: Path, index: int, mode: str) -> None:
    draw, split = divmod(index, 3)
    trial = Trial(split, draw, "r100", "slow_matched_mix", output)
    data = _context(trial, "configs/tcga_ut.yaml")
    validate_protocol(data.config)
    references = _references(data)
    logging.info("Split %d draw %d references %s", split, draw, references)
    features = _features(data, mode)
    scores = {str(s): _score(data, features, s) for s in SIGMAS}
    cosine = torch.nn.functional.cosine_similarity(
        features.val_embeddings.float(), data.cached.val_embeddings.float()
    )
    result = {
        "mode": mode,
        "split": split,
        "draw": draw,
        "references": references,
        "scores": scores,
        "cosine": cosine.mean().item(),
        "train": len(features.train_y),
        "validation": len(features.val_y),
    }
    write_json(output / f"{mode}-{split}-{draw}.json", result)
    logging.info("Validation BA %s", scores)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("index", type=int, choices=range(30))
    parser.add_argument("mode", choices=["frozen", "ce150", *SCHEDULES])
    args = parser.parse_args()
    _run(args.output, args.index, args.mode)

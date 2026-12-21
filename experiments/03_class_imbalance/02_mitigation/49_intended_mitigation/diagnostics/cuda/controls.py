"""Fit validation-only frozen CE and balanced sampling on each draw-zero allocation."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import write_json

from analyze.paths import run_dir
from analyze.select import _validation_ba
from breadth.sampling import load_features_for_df
from intended import (
    load_protocol_config,
    lr_paths,
    sgd_paths,
    cuda_r100_dirs,
    validate_protocol,
)
from lora_ablation import CUDA_MICRO_BATCH, init_seed
from lora_ablation.frozen_cuda import _check_cache, _load_frozen_encoder, _new_head
from lora_ablation.heads import extraction_transform, make_optimizer
from mitigation import TrainHParams, train_hparams
from mitigation.data import eval_arm, load_shard, train_arm
from mitigation.encoder import pool_tokens
from mitigation.images import decode_images, normalize_batch
from mitigation.methods import sample_weights
from mitigation.train.loop import run_training_steps
from prevalence import patients_per_class

RATES = (0.0001, 0.0003, 0.001, 0.003)
DEVICE = torch.device("cuda")
LOGGER = logging.getLogger(__name__)


class Allocation(NamedTuple):
    """Fixed training sample and validation partition for a split."""

    paths: list[str]
    labels: np.ndarray
    counts: np.ndarray
    features: torch.Tensor
    validation: torch.Tensor
    targets: np.ndarray
    cases: np.ndarray
    seed: int


def protocol(dataset: str) -> dict:
    """Load the original refit protocol and check compatibility."""
    config = load_protocol_config(f"configs/{dataset}.yaml")
    validate_protocol(config)
    return config


def _references(config: dict, split: int) -> dict:
    roots = (
        sgd_paths(config)[split],
        lr_paths(config)[split],
        cuda_r100_dirs(config)[split],
    )
    jobs = [(0, "ce", None), (1, "ce", None), (1, "bs", 1.0)]
    jobs.extend((2, "cuda", p) for p in (0.25, 0.5, 1.0))
    return {
        f"{i}_{name}_{param}": 100
        * _validation_ba(run_dir(roots[i], "r100", name, param, 0))
        for i, name, param in jobs
    }


@torch.no_grad()
def embed(
    encoder: torch.nn.Module, transform: dict, images: torch.Tensor
) -> torch.Tensor:
    """Apply the original BF16 training forward on raw, possibly augmented patches."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        return torch.cat(
            [
                pool_tokens(
                    encoder(normalize_batch(batch, transform["mean"], transform["std"]))
                )
                for batch in images.split(CUDA_MICRO_BATCH)
            ]
        )


def _prepare(config: dict, split: int) -> Allocation:
    shard = load_shard(config, split)
    paths, labels, counts = train_arm(
        shard, split, 0, patients_per_class(config), "r100"
    )
    encoder, transform = _load_frozen_encoder(DEVICE)
    _check_cache(shard, encoder, transform, DEVICE)
    images = decode_images(paths, extraction_transform(transform)).to(DEVICE)
    features = embed(encoder, transform, images)
    validation = torch.from_numpy(load_features_for_df(shard.val_df)).half()
    targets = eval_arm(shard.val_df, shard.classes)[1]
    cases = shard.val_df["case_id"].astype(str).to_numpy()
    LOGGER.info("Train %d, validation %d, counts %s", len(labels), len(targets), counts)
    return Allocation(
        paths,
        labels,
        counts,
        features.cpu(),
        validation,
        targets,
        cases,
        init_seed(split, 0),
    )


@torch.no_grad()
def score(head: torch.nn.Module, data: Allocation) -> float:
    """Measure patient-macro balanced accuracy on the locked validation patients."""
    logits = torch.cat(
        [head(x.to(DEVICE).float()).cpu() for x in data.validation.split(8192)]
    )
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite validation scores")
    return 100 * float(
        _macro_recall_mean(data.targets, logits.argmax(1).numpy(), data.cases)
    )


def fit(
    data: Allocation,
    recipe: TrainHParams,
    balanced: bool,
    augment_batch: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], None]
    | None = None,
) -> float:
    """Train matched linear heads with common initialization and sampling seeds."""
    features = data.features.to(DEVICE)
    labels = torch.from_numpy(data.labels).to(DEVICE)
    head = _new_head(features.shape[1], len(data.counts), data.seed).to(DEVICE)
    optimizer, scheduler = make_optimizer(head, recipe)
    weights = sample_weights(data.labels, len(data.counts), "power", float(balanced))

    def loss(index: torch.Tensor) -> torch.Tensor:
        """Forward a common microbatch, optionally replacing augmented features."""
        rows = index.to(DEVICE)
        batch = features[rows]
        if augment_batch is not None:
            augment_batch(head, rows, batch)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return torch.nn.functional.cross_entropy(head(batch), labels[rows])

    run_training_steps(
        weights, recipe, optimizer, scheduler, torch.Generator().manual_seed(0), loss
    )
    return score(head, data)


def _run(dataset: str, split: int, output: Path) -> None:
    config = protocol(dataset)
    refs = _references(config, split)
    data = _prepare(config, split)
    recipe = train_hparams(config, "stage1")._replace(micro_batch=CUDA_MICRO_BATCH)
    results = {}
    for rate in RATES:
        results[str(rate)] = {
            name: fit(data, recipe._replace(lr=rate), balanced)
            for name, balanced in (("ce", False), ("bs", True))
        }
        LOGGER.info("Rate %g: %s", rate, results[str(rate)])
    delta = results[str(RATES[0])]["ce"] - refs["0_ce_None"]
    if abs(delta) > 0.25:
        raise ValueError(f"CE reproduction failed: {delta} pp")
    stem = output / f"{dataset}-{split}"
    torch.save(data._asdict(), stem.with_suffix(".pt"))
    write_json(
        stem.with_suffix(".json"),
        dict(
            dataset=dataset, split=split, references=refs, scores=results, delta=delta
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=["bracs", "tcga_ut"])
    parser.add_argument("split", type=int, choices=range(3))
    args = parser.parse_args()
    _run(args.dataset, args.split, args.output)

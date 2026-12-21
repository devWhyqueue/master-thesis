"""Iterative CUDA with a converged multinomial logistic head and exp-49 validation BA."""

from __future__ import annotations

import argparse
import json
import logging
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
from breadth import LAMBDAS
from breadth.sampling import load_features_for_df
from controls import DEVICE, protocol
from curriculum import check_sizes
from intended import lr_paths
from intended.fit_lr import _arm
from logistic import Head, fit_head, stored_head
from lora_ablation.frozen_cuda import _check_cache, _load_frozen_encoder
from lora_ablation.heads import extraction_transform
from mitigation.data import eval_arm, load_shard, train_arm
from mitigation.encoder import pool_tokens
from mitigation.images import decode_images, normalize_batch
from mitigation.methods import augment
from prevalence import patients_per_class
from prevalence.fit import _shard_context

LOGGER = logging.getLogger(__name__)
ROUNDS = 12
PROBABILITIES = (0.25, 0.5, 1.0)


class Data(NamedTuple):
    """Fixed empirical training rows and validation data in split-local label order."""

    images: torch.Tensor
    train: torch.Tensor
    labels: torch.Tensor
    validation: torch.Tensor
    targets: np.ndarray
    patients: np.ndarray


def _references(config: dict, split: int) -> dict:
    root = lr_paths(config)[split]
    raw = run_dir(root, "r100", "ce", None, 0)
    selection = json.loads((raw / "lambda.json").read_text())
    return dict(
        penalty=selection["selected_lambda"],
        ce=100 * _validation_ba(raw),
        balanced=100 * _validation_ba(run_dir(root, "r1", "ce", None, 0)),
        bs=100 * _validation_ba(run_dir(root, "r100", "bs", 1.0, 0)),
    )


def _data(config: dict, split: int, encoder: torch.nn.Module, transform: dict) -> Data:
    shard = load_shard(config, split)
    g = patients_per_class(config)
    paths, y, counts = train_arm(shard, split, 0, g, "r100")
    context = _shard_context(shard.train_df, shard.classes, split, 0, g)
    arm = _arm(context, "r100")
    if not np.array_equal(y, arm.y) or not np.array_equal(counts, arm.counts):
        raise ValueError("Mismatch between image and feature allocations")
    _check_cache(shard, encoder, transform, DEVICE)
    images = decode_images(paths, extraction_transform(transform)).to(DEVICE)
    val = torch.as_tensor(load_features_for_df(shard.val_df), device=DEVICE)
    return Data(
        images,
        torch.as_tensor(arm.x, device=DEVICE),
        torch.as_tensor(y, device=DEVICE),
        val,
        eval_arm(shard.val_df, shard.classes)[1],
        shard.val_df["case_id"].astype(str).to_numpy(),
    )


def _score(head: Head, data: Data) -> dict:
    preds = (
        torch.cat([head.predict(rows) for rows in data.validation.split(8192)])
        .cpu()
        .numpy()
    )
    ba = 100 * float(_macro_recall_mean(data.targets, preds, data.patients))
    return dict(
        ba=ba, penalty=head.penalty, iterations=head.iterations, gradient=head.gradient
    )


def update_level(level: int, correct: list[int]) -> int:
    """Require strictly over 60 percent at every tested strength, stopping on failure."""
    sizes = check_sizes(level)
    for count, n in zip(correct, sizes):
        if 5 * count <= 3 * n:
            return max(0, level - 1)
    if len(correct) != len(sizes):
        raise ValueError("Missing classifier checks")
    return min(10, level + 1)


class Refits:
    """Build fresh single-view training sets and update each class from the current fit."""

    def __init__(
        self, data: Data, encoder: torch.nn.Module, transform: dict, probability: float
    ):
        self.data = data
        self.encoder = encoder
        self.transform = transform
        self.probability = probability
        self.groups = [
            torch.where(data.labels == c)[0] for c in range(int(data.labels.max()) + 1)
        ]
        self.levels = [0] * len(self.groups)
        self.generator = torch.Generator(device=data.labels.device).manual_seed(0)

    @torch.no_grad()
    def _views(self, rows: torch.Tensor, strength: int) -> torch.Tensor:
        if strength == 0:
            return self.data.train[rows]
        outputs = []
        for batch in rows.split(64):
            patches = torch.stack(
                [
                    augment(x, strength, 10, self.generator)
                    for x in self.data.images[batch].unbind()
                ]
            )
            inputs = normalize_batch(
                patches, self.transform["mean"], self.transform["std"]
            )
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                features = pool_tokens(self.encoder(inputs))
            outputs.append(features.half().double())
        result = torch.cat(outputs)
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite features")
        return result

    def _next(self, head: Head, c: int) -> int:
        indices = self.groups[c]
        correct = []
        for strength, n in enumerate(check_sizes(self.levels[c])):
            pos = torch.randint(
                len(indices), (n,), device=indices.device, generator=self.generator
            )
            predicted = head.predict(self._views(indices[pos], strength))
            correct.append(int((predicted == c).sum().item()))
            if 5 * correct[-1] <= 3 * n:
                break
        return update_level(self.levels[c], correct)

    def training_set(self, head: Head) -> tuple[torch.Tensor, int]:
        """Replace one view per selected patch without retaining past augmentations."""
        self.levels = [self._next(head, c) for c in range(len(self.groups))]
        features = self.data.train.clone()
        replaced = 0
        for indices, level in zip(self.groups, self.levels, strict=True):
            mask = (
                torch.rand(
                    len(indices), device=indices.device, generator=self.generator
                )
                < self.probability
            )
            selected = indices[mask]
            if level and len(selected):
                features[selected] = self._views(selected, level)
                replaced += len(selected)
        return features, replaced


def _run_rounds(state: Refits, refs: dict, ce_dir: Path, condition: bool) -> dict:
    data = state.data
    head = fit_head(data.train, data.labels, refs["penalty"])
    initial = _score(head, data)
    if abs(initial["ba"] - refs["ce"]) > 0.1:
        LOGGER.warning("Checking refit %s against saved CE coefficients", initial)
        head = stored_head(ce_dir, data.train, data.labels, head)
        initial = _score(head, data)
        LOGGER.info("Initial training predictions match the saved CE head")
    if abs(initial["ba"] - refs["ce"]) > 0.1:
        raise ValueError(f"CE mismatch: {initial} vs {refs}")
    LOGGER.info("References %s, CE reproduction %s", refs, initial)
    rounds = []
    features = data.train
    for step in range(1, ROUNDS + 1):
        features, count = state.training_set(head)
        head = fit_head(features, data.labels, refs["penalty"], condition=condition)
        row = dict(step=step, levels=state.levels, replaced=count, **_score(head, data))
        LOGGER.info("Round %s", row)
        rounds.append(row)
    path = [
        _score(
            head
            if lam == head.penalty
            else fit_head(features, data.labels, lam, condition=condition),
            data,
        )
        for lam in LAMBDAS
    ]
    return dict(
        refs=refs, initial=initial, rounds=rounds, path=path, n=len(data.labels)
    )


def _run(output: Path, dataset: str, index: int) -> None:
    candidate, split = divmod(index, 3)
    probability = PROBABILITIES[candidate]
    config = protocol(dataset)
    refs = _references(config, split)
    encoder, transform = _load_frozen_encoder(DEVICE)
    data = _data(config, split, encoder, transform)
    state = Refits(data, encoder, transform, probability)
    ce_dir = run_dir(lr_paths(config)[split], "r100", "ce", None, 0)
    result = _run_rounds(state, refs, ce_dir, condition=dataset == "tcga_ut")
    write_json(
        output / f"{dataset}-{split}-{probability}.json",
        dict(dataset=dataset, split=split, probability=probability, **result),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=["bracs", "tcga_ut"])
    parser.add_argument("index", type=int, choices=range(9))
    args = parser.parse_args()
    _run(args.output, args.dataset, args.index)

"""Refit identical GCL heads and score only the validation partition."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)

from analyze.paths import run_dir
from analyze.select import _validation_ba
from breadth import exp2_split_paths
from breadth.sampling import load_eval_partition
from efficient_lora.readout.mlr import cache_arm
from intended import load_protocol_config, lora_dirs, lr_paths
from mitigation.data import load_shard
from mitigation.methods import CosineHead, gcl_delta, sample_weights
from mitigation.train import Stage1Artifacts, head_logits, run_gcl2
from mitigation.train.stage2 import _train_embeddings_head
from screen import RECIPES, SIGMA, STOPS, Trial, paper_logits


class Allocation(NamedTuple):
    """Fitting and validation context shared by all feature sets."""

    train_cases: np.ndarray
    val_cases: np.ndarray
    cached: Stage1Artifacts
    config: dict
    seed: int
    trial: Trial


def _context(trial: Trial, config_path: str = "configs/bracs.yaml") -> Allocation:
    config = load_protocol_config(config_path)
    shard = load_shard(config, trial.split)
    where = trial.split, trial.draw, trial.arm
    cache = cache_arm(config, (shard.train_df, shard.classes), where)
    manifest = exp2_split_paths(config, trial.split)["data"] / "manifest.csv"
    val, labels, frame = load_eval_partition(manifest, shard.classes, "validation")
    width = val.shape[1]
    cached = Stage1Artifacts(
        torch.as_tensor(cache.x).half(),
        cache.y,
        torch.as_tensor(val).half(),
        labels,
        torch.empty((0, width)),
        np.empty(0, dtype=int),
        cache.counts,
        {},
        True,
        30,
        SIGMA,
    )
    cases = frame["case_id"].astype(str).to_numpy()
    return Allocation(
        cache.cases, cases, cached, config, 1000 * trial.split + trial.draw, trial
    )


def _check_rows(cache: Stage1Artifacts, train, validation, counts) -> None:
    for left, right in zip(
        (cache.train_y, cache.val_y, cache.counts), (train, validation, counts)
    ):
        if not np.array_equal(left, right):
            raise ValueError("Mismatched training or validation allocation")


def _original(data: Allocation, sigma: float = SIGMA) -> Stage1Artifacts:
    trial = data.trial
    paths = lora_dirs(data.config)[trial.split]
    root = run_dir(paths, trial.arm, "gcl", sigma, trial.draw)
    source = torch.load(
        root / "stage1.pt", weights_only=False, mmap=True, map_location="cpu"
    )
    _check_rows(data.cached, source["train_y"], source["val_y"], source["counts"])
    if source["sigma"] != sigma:
        raise ValueError("Unexpected source noise scale")
    return replace(
        data.cached,
        train_embeddings=source["train_embeddings"],
        val_embeddings=source["val_embeddings"],
    )


def _checkpoint(data: Allocation, trial: Trial, step: int) -> Stage1Artifacts:
    if not (trial.path / "complete").is_file():
        raise FileNotFoundError(trial.path)
    with np.load(trial.path / "rows.npz") as rows:
        _check_rows(data.cached, rows["train"], rows["validation"], rows["counts"])
    features = torch.load(trial.path / f"{step}.pt", weights_only=True, mmap=True)
    return replace(
        data.cached,
        train_embeddings=features["train"],
        val_embeddings=features["validation"],
    )


def _paper_head(
    data: Allocation,
    features: Stage1Artifacts,
    *,
    sampler: tuple[float, float] = (0.999, 0.0009),
    raw_sigma: float | None = None,
) -> CosineHead:
    embeddings = features.train_embeddings.float()
    targets = torch.from_numpy(features.train_y)
    gaps = gcl_delta(features.counts)
    weights = sample_weights(
        features.train_y, len(gaps), "gcl", delta=gaps, a=sampler[0], b=sampler[1]
    )
    head = CosineHead(embeddings.shape[1], len(gaps))
    generator = torch.Generator().manual_seed(data.trial.draw)
    delta = torch.as_tensor(gaps, dtype=torch.float32)

    def loss(index: torch.Tensor) -> torch.Tensor:
        """Use the normalized, clipped cloud and the requested noise multiplier."""
        logits = paper_logits(head(embeddings[index]), delta, generator, raw_sigma)
        return torch.nn.functional.cross_entropy(logits, targets[index])

    _train_embeddings_head(weights, head, loss, data.config, generator)
    return head


def _score(
    data: Allocation, features: Stage1Artifacts, sigma: float | None
) -> dict[str, float]:
    torch.manual_seed(data.seed)
    if sigma is None:
        head = _paper_head(data, features)
        val = head_logits(head, features.val_embeddings, 30)
    else:
        head, val, _ = run_gcl2(
            replace(features, sigma=max(sigma, 1e-30)),
            len(features.counts),
            data.config,
            torch.device("cpu"),
            data.trial.draw,
        )
    train = head_logits(head, features.train_embeddings, 30)
    return {
        "train": 100
        * _macro_recall_mean(features.train_y, train.argmax(1), data.train_cases),
        "validation": 100
        * _macro_recall_mean(features.val_y, val.argmax(1), data.val_cases),
    }


def _compare(
    data: Allocation, features: Stage1Artifacts, *, archive: bool = False
) -> dict:
    cosine = torch.nn.functional.cosine_similarity(
        features.val_embeddings.float(), data.cached.val_embeddings.float()
    )
    scales = [SIGMA, 0.0, 0.01, 0.02] if data.trial.arm == "r100" else [SIGMA]
    if data.trial.recipe == "slow_confirm":
        scales = [SIGMA, 0.01]
    elif archive:
        scales.append(0.2)
    return {
        "cosine": cosine.mean().item(),
        "scores": {str(sigma): _score(data, features, sigma) for sigma in scales},
    }


def _evaluate(trial: Trial, archive: bool) -> None:
    data = _context(trial)
    paths = lr_paths(data.config)[trial.split]
    balanced = trial.arm == "r1"
    method, strength = ("ce", None) if balanced else ("bs", 1.0)
    reference = run_dir(paths, trial.arm, method, strength, trial.draw)
    results = {
        "reference": 100 * _validation_ba(reference),
        "cache": _compare(data, data.cached, archive=archive),
    }
    if trial.recipe == "slow_confirm":
        results["slow-25"] = _compare(data, _checkpoint(data, trial, 25))
        results["original-600"] = _compare(data, _original(data))
    elif archive:
        for sigma in (0.02, SIGMA, 0.2):
            results[f"source-{sigma}"] = _compare(
                data, _original(data, sigma), archive=True
            )
    else:
        results.update(_pilot(data))
    prefix = "archive-" if archive else ""
    target = trial.output / f"{prefix}{trial.arm}-{trial.split}-{trial.draw}.json"
    target.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _pilot(data: Allocation) -> dict:
    trial = data.trial
    results = {
        "original-600": _compare(data, _original(data)),
        "original-0": _compare(data, _checkpoint(data, trial, 0)),
    }
    for recipe in RECIPES[:2] if trial.arm == "r1" else (*RECIPES, "paper_mix"):
        variant = trial._replace(recipe=recipe)
        for step in STOPS:
            features = _checkpoint(data, variant, step)
            row = _compare(data, features)
            if recipe in ("mix", "paper_mix"):
                row["scores"]["paper"] = _score(data, features, None)
            results[f"{recipe}-{step}"] = row
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(6))
    parser.add_argument("output", type=Path)
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    ratio, split = divmod(args.index, 3)
    if args.confirm and (args.draw not in (1, 2) or args.archive):
        parser.error("Confirmation uses draws 1 and 2 only, without --archive")
    if (args.archive or args.confirm) and ratio:
        parser.error("Archive and confirmation runs cover r100 only")
    recipe = "slow_confirm" if args.confirm else "original"
    _evaluate(
        Trial(split, args.draw, ("r100", "r1")[ratio], recipe, args.output),
        args.archive,
    )

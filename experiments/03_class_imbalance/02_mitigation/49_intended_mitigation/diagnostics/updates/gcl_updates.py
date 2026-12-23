"""Train GCL's second-stage head on fixed adapted features with larger update budgets."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import write_json

from analyze.paths import run_dir
from analyze.select import _validation_ba
from evaluate import Allocation, _check_rows, _checkpoint, _context, _paper_head
from intended import lora_dirs
from mitigation import gcl_constants
from mitigation.data import eval_arm, load_shard, train_arm
from mitigation.images import decode_transform
from mitigation.methods import gcl_delta, sample_weights
from mitigation.train import (
    Stage1Artifacts,
    forward_embeddings,
    head_logits,
    run_gcl2,
    stream_embeddings,
)
from mitigation.train.stage1 import ArmBatch, Stage1Extras, run_stage1
from prevalence import patients_per_class
from screen import Trial

FACTORS = (1, 2, 4, 16)
BRACS_SIGMA = 0.01
BRACS_FEATURES = Path("outputs/gcl-audit.v6hcYA")
LOGGER = logging.getLogger(__name__)


def _original_scores(data: Allocation) -> dict[float, float]:
    split, draw, arm = data.trial[:3]
    scales = data.config["sources"]["mitigation_grid"][arm]["stage2"]["gcl2"]
    root = lora_dirs(data.config)[split]
    return {
        s: 100 * _validation_ba(run_dir(root, arm, "gcl2", s, draw)) for s in scales
    }


def _adapt(data: Allocation, sigma: float) -> tuple[Stage1Artifacts, dict]:
    config, trial = data.config, data.trial
    shard, device = load_shard(config, trial.split), torch.device("cuda")
    paths, labels, counts = train_arm(
        shard, trial.split, trial.draw, patients_per_class(config), trial.arm
    )
    val_paths, val_y = eval_arm(shard.val_df, shard.classes)
    _check_rows(data.cached, labels, val_y, counts)
    audit: dict = {}
    torch.manual_seed(data.seed)
    arm, extras = (
        ArmBatch(paths, labels, counts, len(counts)),
        Stage1Extras(audit=audit),
    )
    stage = run_stage1(config, device, arm, "gcl", sigma, trial.draw, extras=extras)
    transform = stage.data_config
    pixels = (tuple(transform["mean"]), tuple(transform["std"]), device)
    train = forward_embeddings(stage.encoder, stage.images, *pixels)
    decode = decode_transform(transform)
    validation = stream_embeddings(stage.encoder, val_paths, decode, *pixels)
    if not torch.isfinite(train).all() or not torch.isfinite(validation).all():
        raise ValueError("Nonfinite embeddings")
    adapted = replace(data.cached, train_embeddings=train, val_embeddings=validation)
    return replace(adapted, sigma=sigma), audit


def _stored(data: Allocation, sigma: float) -> tuple[Stage1Artifacts, dict]:
    path = data.trial.output / f"features-{data.trial.split}-{data.trial.draw}.pt"
    if not path.is_file():
        features, audit = _adapt(data, sigma)
        payload = {
            "train": features.train_embeddings,
            "validation": features.val_embeddings,
        }
        torch.save({**payload, "sigma": sigma, "audit": audit}, path)
        return features, audit
    saved = torch.load(path, weights_only=False, map_location="cpu")
    if saved["sigma"] != sigma:
        raise ValueError("Stored features use another noise scale")
    embeddings = saved["train"], saved["validation"]
    return replace(
        data.cached,
        train_embeddings=embeddings[0],
        val_embeddings=embeddings[1],
        sigma=sigma,
    ), saved["audit"]


def _head(data: Allocation, features: Stage1Artifacts, bracs: bool) -> torch.nn.Module:
    torch.manual_seed(data.seed)
    if bracs:
        sampler = gcl_constants(data.config)[1:]
        return _paper_head(data, features, sampler=sampler, raw_sigma=BRACS_SIGMA)
    classes, cpu = len(features.counts), torch.device("cpu")
    return run_gcl2(features, classes, data.config, cpu, data.trial.draw)[0]


def score(
    data: Allocation, features: Stage1Artifacts, head: torch.nn.Module
) -> dict[str, float]:
    """Sampler-weighted training loss without noise, and patient-macro BA in percent."""
    scale, lower, span = gcl_constants(data.config)
    train = head_logits(head, features.train_embeddings, scale)
    validation = head_logits(head, features.val_embeddings, scale)
    if not np.isfinite(validation).all():
        raise ValueError("Nonfinite validation logits")
    gaps, labels = gcl_delta(features.counts), features.train_y
    weights = sample_weights(labels, len(gaps), "gcl", delta=gaps, a=lower, b=span)
    losses = torch.nn.functional.cross_entropy(
        torch.from_numpy(train), torch.from_numpy(labels), reduction="none"
    ).numpy()
    train_ba = _macro_recall_mean(labels, train.argmax(1), data.train_cases)
    accuracy = _macro_recall_mean(features.val_y, validation.argmax(1), data.val_cases)
    return {
        "train_loss": float(np.average(losses, weights=weights)),
        "train_ba": 100 * float(train_ba),
        "validation": 100 * float(accuracy),
    }


def _run(output: Path, dataset: str, index: int, steps: int | None) -> None:
    offset, split = divmod(index, 3)
    draw, bracs = 1 + offset, dataset == "bracs"
    source = BRACS_FEATURES if bracs else output
    trial = Trial(split, draw, "r100", "slow_matched_mix", source)
    data = _context(trial, f"configs/{dataset}.yaml")
    recipes = data.config["mitigation"]["train"]
    recipes["stage1"]["steps"] = steps or recipes["stage1"]["steps"]
    result = {"dataset": dataset, "split": split, "draw": draw}
    if bracs:
        features = _checkpoint(data, trial, 25)
    else:
        original = _original_scores(data)
        sigma = max(original, key=lambda s: (original[s], -s))
        features, audit = _stored(data, sigma)
        result.update(sigma=sigma, original=original[sigma], stage1=audit)
    base, result["scores"] = recipes["stage2"]["steps"], {}
    for factor in FACTORS:
        recipes["stage2"]["steps"] = factor * base
        head = _head(data, features, bracs)
        result["scores"][str(factor)] = score(data, features, head)
        LOGGER.info("Factor %d: %s", factor, result["scores"][str(factor)])
    write_json(output / f"gcl-{dataset}-{split}-{draw}.json", result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=["bracs", "tcga_ut"])
    parser.add_argument("index", type=int, choices=range(6))
    parser.add_argument("--steps", type=int, help="encoder budget of a smoke test")
    args = parser.parse_args()
    _run(args.output, args.dataset, args.index, args.steps)

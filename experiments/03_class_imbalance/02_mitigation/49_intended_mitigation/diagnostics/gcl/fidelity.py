"""Paired validation comparison of cloud settings under conservative adaptation."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
from imbalance_benchmark.analysis.inference.bootstrap import (
    PatientWeights,
    case_class_divisor,
    resample_patient_weights,
    build_strata,
    weighted_balanced_accuracy,
)
from imbalance_benchmark.analysis.query import load_test_identity

from breadth import BOOTSTRAP_SEED, exp2_split_paths
from centre.analyze import pooled
from decomposition.model import draw_weights
from evaluate import Allocation, _checkpoint, _context, _paper_head
from mitigation import gcl_constants
from mitigation.train import Stage1Artifacts, head_logits, run_gcl2
from screen import FOLLOW_UP, Trial

REPLICATES = 10000


class Validation(NamedTuple):
    """Patient weights common to all configurations and draws."""

    weights: PatientWeights
    divisor: np.ndarray


def _design(data: Allocation) -> Validation:
    frames = []
    for split in range(3):
        manifest = exp2_split_paths(data.config, split)["data"] / "manifest.csv"
        identity = load_test_identity(manifest, is_mil=False, split_name="validation")
        frames.append(identity.assign(patient_split=split))
    current = frames[data.trial.split]
    cases = current["case_id"].to_numpy()
    if not np.array_equal(cases, data.val_cases):
        raise ValueError("Validation identities do not match")
    strata = build_strata(pd.concat(frames, ignore_index=True))
    ids, weights = resample_patient_weights(
        strata, REPLICATES, np.random.default_rng(BOOTSTRAP_SEED)
    )
    columns = np.column_stack((np.ones(len(ids)), weights))
    position = {case: i for i, case in enumerate(ids)}
    row_ids = np.array([position[case] for case in cases])
    divisor = case_class_divisor(cases, current["cancer_type"].to_numpy())
    return Validation(PatientWeights(row_ids, columns), divisor)


def _accuracy(
    design: Validation, labels: np.ndarray, predictions: np.ndarray
) -> np.ndarray:
    classes = np.unique(labels)
    if not np.array_equal(classes, np.arange(7)):
        raise ValueError("BRACS validation requires all seven classes")
    return 100 * weighted_balanced_accuracy(
        labels, predictions, design.weights, len(classes), design.divisor
    )


def _predictions(data: Allocation, features: Stage1Artifacts, mode: str) -> np.ndarray:
    torch.manual_seed(data.seed)
    if mode == "raw":
        _, logits, _ = run_gcl2(
            replace(features, sigma=0.01),
            len(features.counts),
            data.config,
            torch.device("cpu"),
            data.trial.draw,
        )
    else:
        _, lower, span = gcl_constants(data.config)
        sampler = (0.999, 0.0009) if mode == "paper_both" else (lower, span)
        amplitude = 0.01 if mode == "matched" else None
        head = _paper_head(data, features, sampler=sampler, raw_sigma=amplitude)
        logits = head_logits(head, features.val_embeddings, 30)
    return logits.argmax(1)


def _evaluate(trial: Trial) -> None:
    data = _context(trial)
    design = _design(data)
    scores = {}
    for recipe in FOLLOW_UP:
        features = _checkpoint(data, trial._replace(recipe=recipe), 25)
        for mode in ("raw", "matched", "paper_cloud", "paper_both"):
            predictions = _predictions(data, features, mode)
            scores[f"{recipe}/{mode}"] = _accuracy(design, features.val_y, predictions)
    target = trial.output / f"fidelity-{trial.split}-{trial.draw}.npz"
    np.savez(target, **scores)


def _pool(output: Path) -> None:
    records = []
    for split in range(3):
        for draw in (1, 2):
            with np.load(output / f"fidelity-{split}-{draw}.npz") as arrays:
                records.append(dict(arrays))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = draw_weights(np.repeat(np.arange(3), 2), 2, REPLICATES + 1, rng)
    raw = {key: np.stack([r[key] for r in records]) for key in records[0]}
    scores = {key: pooled(values, weights) for key, values in raw.items()}
    result = {}
    for key, values in scores.items():
        delta = values - scores["slow_confirm/raw"]
        result[key] = {
            "by_split_draw": raw[key][:, 0].tolist(),
            "validation": values[0],
            "difference": delta[0],
            "interval": np.quantile(delta[1:], [0.025, 0.975]).tolist(),
        }
    target = output / "fidelity.json"
    target.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("0", "1", "2", "pool"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--draw", type=int, choices=(1, 2))
    args = parser.parse_args()
    if args.split == "pool":
        _pool(args.output)
    elif args.draw is None:
        parser.error("Provide --draw when fitting classifiers")
    else:
        _evaluate(
            Trial(int(args.split), args.draw, "r100", "slow_confirm", args.output)
        )

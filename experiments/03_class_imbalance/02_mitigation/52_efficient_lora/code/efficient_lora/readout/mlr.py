"""Balanced MLR readout of frozen representations: exp-49's lambda path, selection, and records.

Every representation (each LoRA checkpoint, the original exp-41 LoRA CE embeddings) gets the same
readout: full inverse-frequency row weights, the nine-value lambda path, and exp-25's validation
selection on patient-macro BA. Training rows must match the pretrained cache's rows exactly; the
drift of each representation from the cache is recorded alongside. Test logits are computed only
for a locked candidate whose test embeddings exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from decodability.linear import LinearFitResult
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import RUN_RECORD_NAME, write_json

from breadth import LAMBDAS
from breadth.fit import EvalPartition, init_shard
from breadth.sampling import load_features_for_df

from prevalence import patients_per_class
from prevalence.fit import _shard_context, arm_row_index, class_counts

from mitigation.train import EvalSplit, RunMeta, evaluate_and_record

from intended.fit_lr import LAMBDA_NAME, balanced_weights
from intended.lam import (
    fit_lambda_path,
    logits,
    save_path,
    select_lambda,
    validation_scores,
)

from efficient_lora import BALANCE_POWER, record_dir

__all__ = [
    "CacheArm",
    "Readout",
    "cache_arm",
    "drift",
    "fit_readout",
    "load_split",
    "write_record",
]


class CacheArm(NamedTuple):
    """One arm's training rows in the pretrained cache: features, targets, counts, patients, images."""

    x: np.ndarray
    y: np.ndarray
    counts: np.ndarray
    cases: np.ndarray
    paths: list[str]


class Readout(NamedTuple):
    """A fitted lambda path, its validation selection, and the selected fit's training BA."""

    fits: list[LinearFitResult]
    selection: dict[str, Any]
    train_ba: float

    @property
    def best(self) -> LinearFitResult:
        """The validation-selected fit."""
        return self.fits[self.selection["selected_index"]]


def load_split(
    config: dict[str, Any], split: int
) -> tuple[Any, list[str], EvalPartition]:
    """exp-5's train manifest, class names and validation/test partitions of one split."""
    train_df, names, evals, _ = init_shard(config, split)
    return train_df, names, evals


def cache_arm(
    config: dict[str, Any], manifest: tuple[Any, list[str]], where: tuple[int, int, str]
) -> CacheArm:
    """exp-25's realized allocation of one (split, draw, arm), read from the pretrained feature cache."""
    split, draw, arm = where
    shard = _shard_context(*manifest, split, draw, patients_per_class(config))
    counts = class_counts(arm, shard.perm, shard.available, shard.pool_counts, shard.g)
    rows, y = arm_row_index(shard.train_df, shard.names, shard.patients, counts)
    frame = shard.train_df.loc[rows]
    return CacheArm(
        load_features_for_df(frame).astype(np.float64),
        y,
        np.asarray(counts, dtype=np.int64),
        frame["case_id"].astype(str).to_numpy(),
        frame["image_path"].astype(str).tolist(),
    )


def drift(adapted: np.ndarray, cached: np.ndarray) -> dict[str, float]:
    """Row-wise cosine similarity and relative L2 distance of a representation to the cache."""
    a, b = np.asarray(adapted, dtype=np.float64), np.asarray(cached, dtype=np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = (a * b).sum(axis=1) / norms
    relative = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return {"mean_cosine": float(cosine.mean()), "mean_rel_l2": float(relative.mean())}


def check_rows(arm: CacheArm, stored: dict[str, Any], evals: EvalPartition) -> None:
    """A representation's stored targets (``train_y``, ``counts``, ``val_y``, ...) must match the cache's."""
    if not (
        np.array_equal(arm.y, stored["train_y"])
        and np.array_equal(arm.counts, stored["counts"])
    ):
        raise ValueError("training rows differ from the pretrained cache allocation")
    for key in ("val_y", "test_y"):
        if key in stored and not np.array_equal(
            np.asarray(stored[key]), getattr(evals, key)
        ):
            raise ValueError(f"{key} differs from the evaluation partition")


def fit_readout(
    x: np.ndarray, val_x: np.ndarray, arm: CacheArm, evals: EvalPartition
) -> Readout:
    """Balanced MLR on representation (``x``, ``val_x``) of ``arm``'s rows; lambda from validation only."""
    fits = fit_lambda_path(x, arm.y, balanced_weights(arm.y, arm.counts, BALANCE_POWER))
    cases = evals.val_id["case_id"].astype(str).to_numpy()
    index = select_lambda(fits, val_x, evals.val_y, cases)
    selection = {
        "selected_index": index,
        "selected_lambda": LAMBDAS[index],
        "val_scores": validation_scores(fits, val_x, evals.val_y, cases),
        "converged": [bool(fit.converged) for fit in fits],
    }
    train_pred = logits(fits[index], x).argmax(axis=1)
    return Readout(
        fits, selection, 100.0 * _macro_recall_mean(arm.y, train_pred, arm.cases)
    )


def write_record(
    config: dict[str, Any],
    where: tuple[int, int, str, str],
    readout: Readout,
    features: tuple[np.ndarray, np.ndarray],
    context: tuple[EvalPartition, list[str], np.ndarray, dict[str, Any]],
) -> Path:
    """Standard run record (val/test logits at the selected lambda) plus ``lambda.json`` with ``extra``."""
    split, draw, arm, method = where
    evals, names, class_counts_, extra = context
    out_dir = record_dir(config, split, arm, method, draw)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path(out_dir / "mlr_path.npz", readout.fits)
    write_json(
        out_dir / LAMBDA_NAME,
        {**readout.selection, "train_ba": readout.train_ba, **extra},
    )
    counts = dict(zip(names, (int(c) for c in class_counts_)))
    evaluate_and_record(
        out_dir,
        RunMeta(config, method, None, arm, counts),
        EvalSplit(logits(readout.best, features[0]), evals.val_y, evals.val_id),
        EvalSplit(logits(readout.best, features[1]), evals.test_y, evals.test_id),
    )
    return out_dir


def record_done(
    config: dict[str, Any], split: int, draw: int, arm: str, method: str
) -> bool:
    """A record is complete once its run record exists (written last)."""
    return (record_dir(config, split, arm, method, draw) / RUN_RECORD_NAME).is_file()


def as_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Float64 copy of a stored (FP16) embedding tensor."""
    return tensor.double().numpy()

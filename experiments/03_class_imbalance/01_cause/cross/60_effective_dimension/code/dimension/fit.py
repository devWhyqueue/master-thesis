"""Every fit of one (split, draw): learning curve, top-k components and the ratio-100 arm."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.datasets.features.cache import reset_feature_bank

from breadth import LAMBDAS
from breadth.fit import EvalPartition, init_shard

from intended.fit_lr import ArmData, _arm
from intended.lam import logits, select_lambda, validation_scores

from prevalence import balanced_of, patients_per_class
from prevalence.fit import _Shard, _shard_context

from dimension import spectrum_path, unit_path
from dimension.solver import Axes, effective_rank, logistic_path, principal_axes

__all__ = ["fit_shard", "nested_rows"]

LOGGER = logging.getLogger(__name__)


class _Fitter(NamedTuple):
    """What every unit of one shard shares."""

    config: dict[str, Any]
    split: int
    draw: int
    evals: EvalPartition
    rarest: int

    def pending(self, unit: str) -> bool:
        """Whether this unit still has to be fitted."""
        return not unit_path(self.config, unit, self.split, self.draw).is_file()


def _tensor(values: np.ndarray) -> torch.Tensor:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.from_numpy(np.asarray(values)).to(device)


def _save(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, **arrays)
    partial.replace(path)


def nested_rows(y: np.ndarray, patients: int, per_patient: int) -> np.ndarray:
    """Rows of the first ``patients`` patients of every class in a balanced, class-sorted arm."""
    chosen = [np.flatnonzero(y == c)[: patients * per_patient] for c in np.unique(y)]
    return np.concatenate(chosen)


def _rare_probability(scores: np.ndarray, rarest: int) -> np.ndarray:
    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (shifted[:, rarest] / shifted.sum(axis=1)).astype(np.float32)


def _fit_unit(
    fitter: _Fitter, unit: str, rows: tuple[np.ndarray, np.ndarray], axes: Axes | None
) -> None:
    """Fit one lambda path, select on validation and store test predictions of every lambda."""
    x, y = _tensor(rows[0]), _tensor(rows[1])
    evals = fitter.evals
    fits = logistic_path(x, y, axes or principal_axes(x), LAMBDAS)
    val_cases = evals.val_id["case_id"].astype(str).to_numpy()
    test_cases = evals.test_id["case_id"].astype(str).to_numpy()
    scores = [logits(fit, evals.test_x) for fit in fits]
    train_hits = [logits(fit, rows[0]).argmax(1) == rows[1] for fit in fits]
    val = validation_scores(fits, evals.val_x, evals.val_y, val_cases)
    _save(
        unit_path(fitter.config, unit, fitter.split, fitter.draw),
        selected=select_lambda(fits, evals.val_x, evals.val_y, val_cases),
        converged=np.array([fit.converged for fit in fits]),
        iterations=np.array([fit.n_iter for fit in fits]),
        validation_ba=np.array([np.nan if v is None else 100 * v for v in val]),
        train_ba=np.array(
            [
                100 * np.mean([h[rows[1] == c].mean() for c in np.unique(rows[1])])
                for h in train_hits
            ]
        ),
        test_ba=np.array(
            [
                100 * _macro_recall_mean(evals.test_y, s.argmax(1), test_cases)
                for s in scores
            ]
        ),
        test_predictions=np.stack([s.argmax(1) for s in scores]).astype(np.int16),
        rare_probability=np.stack(
            [_rare_probability(s, fitter.rarest) for s in scores]
        ),
        rarest=fitter.rarest,
        class_counts=np.bincount(rows[1]),
    )
    LOGGER.info("%s: iterations %s", unit, [fit.n_iter for fit in fits])


def _save_spectrum(fitter: _Fitter, arm: ArmData, axes: Axes, shard: _Shard) -> None:
    per_class = [
        principal_axes(_tensor(arm.x[arm.y == c])).variances.cpu().numpy()
        for c in np.unique(arm.y)
    ]
    dim = arm.x.shape[1]
    _save(
        spectrum_path(fitter.config, fitter.split, fitter.draw),
        pooled=np.pad(axes.variances.cpu().numpy(), (0, dim - len(axes.variances))),
        within=np.stack([np.pad(v, (0, dim - len(v))) for v in per_class]),
        pooled_rank=effective_rank(axes.variances.cpu().numpy()),
        within_ranks=np.array([effective_rank(v) for v in per_class]),
        unique_patients=np.array(
            [
                len({p for drawn in shard.patients for p in drawn[:size]})
                for size in fitter.config["protocol"]["patients"]
            ]
        ),
    )


def _fit_balanced(fitter: _Fitter, shard: _Shard) -> None:
    protocol = fitter.config["protocol"]
    arm = _arm(shard, "r1")
    axes = principal_axes(_tensor(arm.x))
    if fitter.pending("spectrum"):
        _save_spectrum(fitter, arm, axes, shard)
    for size in protocol["patients"]:
        if fitter.pending(f"P{size}"):
            rows = nested_rows(arm.y, size, balanced_of(shard.g))
            _fit_unit(fitter, f"P{size}", (arm.x[rows], arm.y[rows]), None)
    for k in protocol["components"]:
        if fitter.pending(f"k{k}"):
            _fit_unit(fitter, f"k{k}", (arm.x, arm.y), axes.top(k))


def fit_shard(config: dict[str, Any], split: int, draw: int) -> None:
    """Fit every pending unit of one (split, draw)."""
    reset_feature_bank()
    train, names, evals, _ = init_shard(config, split)
    evals = replace(
        evals,
        val_x=evals.val_x.astype(np.float64),
        test_x=evals.test_x.astype(np.float64),
    )
    shard = _shard_context(train, names, split, draw, patients_per_class(config))
    fitter = _Fitter(config, split, draw, evals, int(shard.perm[-1]))
    _fit_balanced(fitter, shard)
    if fitter.pending("r100"):
        arm = _arm(shard, "r100")
        _fit_unit(fitter, "r100", (arm.x, arm.y), None)

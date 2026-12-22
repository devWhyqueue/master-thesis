"""One split's features and one draw's frozen CE head, checked against exp-49 and the diagnostics."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from decodability.linear import LinearFitResult
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import read_run_record
from imbalance_benchmark.datasets.features.cache import reset_feature_bank

from analyze.paths import run_dir
from analyze.select import _validation_ba

from breadth import LAMBDAS
from breadth.fit import EvalPartition, init_shard

from intended import lr_paths
from intended.fit_lr import LAMBDA_NAME, PATH_NAME, ArmData, _arm
from intended.lam import load_path, logits

from prevalence import patients_per_class
from prevalence.fit import _shard_context

from disalign_revision import GRIDS, METHOD, SAME_BA_PP, Fit, intended_config
from disalign_revision.selection import references

__all__ = ["Readout", "SplitData", "load_readout", "load_split_data", "score"]


class SplitData(NamedTuple):
    """Training manifest, class names, evaluation partitions and diagnostic references of one split."""

    config: dict[str, Any]
    split: int
    names: list[str]
    train: pd.DataFrame
    evals: EvalPartition
    references: pd.DataFrame


class Readout(NamedTuple):
    """One allocation's training rows and its frozen CE head."""

    arm: ArmData
    head: LinearFitResult
    penalty: float


def _require_same(found: float, expected: float, what: str) -> None:
    if not abs(found - expected) <= SAME_BA_PP:
        raise ValueError(f"{what}: {found} differs from {expected}")


def score(evals: EvalPartition, scores: np.ndarray) -> float:
    """Validation patient-macro BA in percent."""
    cases = evals.val_id["case_id"].astype(str).to_numpy()
    return 100.0 * _macro_recall_mean(evals.val_y, scores.argmax(axis=1), cases)


def load_split_data(
    config: dict[str, Any], split: int, with_test: bool = False
) -> SplitData:
    """One split's data in a fresh feature bank; the test partition is emptied unless ``with_test``."""
    reset_feature_bank()
    train, names, evals, _ = init_shard(config, split)
    if not with_test:
        evals = replace(
            evals,
            test_x=evals.test_x[:0],
            test_y=evals.test_y[:0],
            test_id=evals.test_id.iloc[:0],
        )
    dataset = config["dataset"]["name"]
    return SplitData(config, split, names, train, evals, references(dataset))


def _check_diagnostics(data: SplitData, draw: int, penalty: float) -> None:
    paths = lr_paths(intended_config(data.config))[data.split]
    row = data.references.loc[(data.split, draw)]
    where = f"split {data.split} draw {draw}"
    if penalty != row["penalty"]:
        raise ValueError(f"{where}: CE penalty {penalty} differs from the diagnostics")
    stored = {"ce": ("ce", None), "bs": ("bs", 1.0)}
    stored |= {gamma: (METHOD, gamma) for gamma in GRIDS["ablation"]}
    for column, (method, param) in stored.items():
        directory = run_dir(paths, "r100", method, param, draw)
        found = 100.0 * _validation_ba(directory)
        _require_same(found, row[column], f"{where} {column}")


def _load_head(directory: Path) -> tuple[LinearFitResult, float]:
    selection = json.loads((directory / LAMBDA_NAME).read_text(encoding="utf-8"))
    index = selection["selected_index"]
    head = load_path(directory / PATH_NAME)[index]
    if not head.converged or LAMBDAS[index] != selection["selected_lambda"]:
        raise ValueError(f"invalid CE head: {directory}")
    return head, LAMBDAS[index]


def _check_record(
    data: SplitData, directory: Path, arm: ArmData, head: LinearFitResult
) -> None:
    """Class counts, validation BA and, once loaded, test rows of the stored CE record."""
    fields = ("labels", "preds")
    record = read_run_record(directory, array_fields=fields)
    if record is None:
        raise ValueError(f"missing CE record: {directory}")
    if [record["class_counts"].get(name) for name in data.names] != arm.counts.tolist():
        raise ValueError(f"class counts differ from the CE record: {directory}")
    evals, splits = data.evals, record["splits"]
    _require_same(
        score(evals, logits(head, evals.val_x)),
        100.0 * splits["validation"]["endpoints"]["patient_macro_balanced_accuracy"],
        f"CE validation BA at {directory}",
    )
    if len(evals.test_y):
        expected = (evals.test_y, logits(head, evals.test_x).argmax(axis=1))
        if not all(
            np.array_equal(splits["test"][k], v) for k, v in zip(fields, expected)
        ):
            raise ValueError(f"test rows differ from the CE record: {directory}")


def load_readout(data: SplitData, fit: Fit) -> Readout:
    """Training rows and CE head; raises unless counts, penalty and predictions match the sources."""
    config = data.config
    quota = patients_per_class(config)
    context = _shard_context(data.train, data.names, fit.split, fit.draw, quota)
    arm = _arm(context, fit.arm)
    paths = lr_paths(intended_config(config))[fit.split]
    directory = run_dir(paths, fit.arm, "ce", None, fit.draw)
    head, penalty = _load_head(directory)
    _check_record(data, directory, arm, head)
    if fit.arm == "r100":
        _check_diagnostics(data, fit.draw, penalty)
    return Readout(arm, head, penalty)

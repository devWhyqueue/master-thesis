"""One shard's data, checked against exp-49's CE records, and one OKO candidate's lambda path."""

from __future__ import annotations

from typing import Any

import numpy as np
from decodability.linear import LinearFitResult
from imbalance_benchmark.common import read_run_record
from imbalance_benchmark.datasets.features.cache import reset_feature_bank

from analyze.paths import run_dir

from breadth.fit import init_shard

from intended import lr_paths
from intended.fit_lr import ArmData, _arm, _Context, _selection
from intended.lam import fit_lambda_path

from prevalence import patients_per_class
from prevalence.fit import _Shard, _shard_context

from oko_readout import intended_config
from oko_readout.sets import draw_sets, set_means, to_example_head

__all__ = ["fit_candidate", "load_arm", "load_shard"]


def load_shard(
    config: dict[str, Any], split: int, draw: int
) -> tuple[_Context, _Shard]:
    """Evaluation partitions and training allocation of one (split, draw) in a fresh bank."""
    reset_feature_bank()
    train, names, evals, _ = init_shard(config, split)
    shard = _shard_context(train, names, split, draw, patients_per_class(config))
    paths = lr_paths(config)[split]
    return _Context(config, split, draw, names, evals, paths), shard


def load_arm(ctx: _Context, shard: _Shard, name: str) -> ArmData:
    """One arm's rows; raises unless class counts and test labels equal exp-49's CE record."""
    arm = _arm(shard, name)
    paths = lr_paths(intended_config(ctx.config))[ctx.split]
    directory = run_dir(paths, name, "ce", None, ctx.draw)
    record = read_run_record(directory, splits=("test",), array_fields=("labels",))
    counts = dict(zip(ctx.names, arm.counts.tolist()))
    if (
        record is None
        or record["class_counts"] != counts
        or not np.array_equal(record["splits"]["test"]["labels"], ctx.evals.test_y)
    ):
        raise ValueError(f"rows differ from the CE record at {directory}")
    return arm


def fit_candidate(
    ctx: _Context, arm: ArmData, k: int, multiplier: int
) -> tuple[LinearFitResult, dict[str, Any]]:
    """The validation-selected single-example head of one k, with its selection record."""
    pair_classes, rows = draw_sets(arm, k, multiplier, (ctx.split, ctx.draw))
    path = fit_lambda_path(set_means(arm.x, rows), pair_classes)
    heads = [to_example_head(fit, k) for fit in path]
    selection = _selection(ctx, heads)
    sizes = {"k": k, "multiplier": multiplier, "n_sets": len(rows)}
    return heads[selection["selected_index"]], {**selection, **sizes}

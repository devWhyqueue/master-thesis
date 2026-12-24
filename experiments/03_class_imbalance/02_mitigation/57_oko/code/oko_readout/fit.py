"""Main CPU stage: every k at both class ratios of one (split, draw), with the locked set count."""

from __future__ import annotations

from typing import Any

from imbalance_benchmark.common import RUN_RECORD_NAME

from analyze.paths import run_dir

from intended import ARMS, lr_paths
from intended.fit_lr import _record
from intended.lam import logits

from oko_readout import METHOD
from oko_readout.candidate import fit_candidate, load_arm, load_shard
from oko_readout.screen import load_lock

__all__ = ["fit_shard"]


def fit_shard(config: dict[str, Any], split: int, draw: int) -> int:
    """Fit the shard's missing candidates; the run record is written last, so fits resume."""
    multiplier = load_lock(config)["multiplier"]
    paths = lr_paths(config)[split]
    pending = [
        (name, k)
        for name in ARMS
        for k in config["oko"]["odd_counts"]
        if not (run_dir(paths, name, METHOD, k, draw) / RUN_RECORD_NAME).is_file()
    ]
    if not pending:
        return 0
    ctx, shard = load_shard(config, split, draw)
    arms = {name: load_arm(ctx, shard, name) for name in {name for name, _ in pending}}
    for name, k in pending:
        head, selection = fit_candidate(ctx, arms[name], k, multiplier)
        pair = (logits(head, ctx.evals.val_x), logits(head, ctx.evals.test_x))
        _record(ctx, arms[name], (METHOD, float(k)), pair, selection)
    return len(pending)

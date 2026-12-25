"""Main CPU stage: LDAM-DRW per margin and the matched control, both ratios of one (split, draw)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from imbalance_benchmark.common import RUN_RECORD_NAME

from analyze.paths import run_dir

from intended import ARMS, lr_paths
from intended.fit_lr import _record

from mitigation.train import head_logits

from oko_readout.candidate import load_arm, load_shard

from ldam_readout import CONTROL, METHOD, SCALE
from ldam_readout.screen import load_lock
from ldam_readout.train import Knobs, select_lr

__all__ = ["fit_shard"]


def fit_shard(config: dict[str, Any], split: int, draw: int) -> int:
    """Fit the shard's missing candidates; the run record is written last, so fits resume."""
    start = load_lock(config)["start"]
    knobs = {(METHOD, m): Knobs(m, start) for m in config["ldam"]["max_m"]}
    knobs[CONTROL, None] = Knobs(0.0, 1.0)
    paths = lr_paths(config)[split]
    pending = [
        (name, key)
        for name in ARMS
        for key in knobs
        if not (run_dir(paths, name, *key, draw) / RUN_RECORD_NAME).is_file()
    ]
    if not pending:
        return 0
    ctx, shard = load_shard(config, split, draw)
    arms = {name: load_arm(ctx, shard, name) for name in {name for name, _ in pending}}
    val_x, test_x = (
        torch.from_numpy(np.asarray(x)).float()
        for x in (ctx.evals.val_x, ctx.evals.test_x)
    )
    for name, key in pending:
        head, selection = select_lr(ctx, arms[name], val_x, knobs[key])
        pair = (head_logits(head, val_x, SCALE), head_logits(head, test_x, SCALE))
        _record(ctx, arms[name], key, pair, selection)
    return len(pending)

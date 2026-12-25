"""CPU stage: SMOTE with every k at ratio 100 of one (split, draw)."""

from __future__ import annotations

from typing import Any

from imbalance_benchmark.common import RUN_RECORD_NAME

from analyze.paths import run_dir

from intended import lr_paths
from intended.fit_lr import _record, _selection
from intended.lam import fit_lambda_path, logits

from oko_readout.candidate import load_arm, load_shard

from smote_readout import ARM, METHOD
from smote_readout.oversample import draw_synthetic, oversample

__all__ = ["fit_shard"]


def fit_shard(config: dict[str, Any], split: int, draw: int) -> int:
    """Fit the shard's missing candidates; the run record is written last, so fits resume."""
    paths = lr_paths(config)[split]
    pending = [
        k
        for k in config["smote"]["neighbours"]
        if not (run_dir(paths, ARM, METHOD, k, draw) / RUN_RECORD_NAME).is_file()
    ]
    if not pending:
        return 0
    ctx, shard = load_shard(config, split, draw)
    arm = load_arm(ctx, shard, ARM)
    for k in pending:
        draws = draw_synthetic(arm, k, (split, draw))
        path = fit_lambda_path(*oversample(arm, draws))
        selection = {**_selection(ctx, path), "k": k, "n_synthetic": len(draws.base)}
        best = path[selection["selected_index"]]
        pair = (logits(best, ctx.evals.val_x), logits(best, ctx.evals.test_x))
        _record(ctx, arm, (METHOD, float(k)), pair, selection)
    return len(pending)

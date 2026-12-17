"""CPU stage: balanced MLR on every finished LoRA checkpoint of a split (resumable).

Every checkpoint without a summary is fitted; once the split's (recipe, step) is locked and the
run's test embeddings exist, the locked candidate's standard run record is written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import output_root, write_json


from intended.lam import load_path, save_path

from efficient_lora import (
    AUDIT_NAME,
    CHECKPOINTS,
    checkpoint_file,
)
from efficient_lora.readout.mlr import (
    CacheArm,
    Readout,
    as_numpy,
    cache_arm,
    check_rows,
    drift,
    fit_readout,
    load_split,
    record_done,
    write_record,
)
from efficient_lora.selection import load_lock, summary_path

__all__ = ["sweep_split"]


def _finished_runs(
    config: dict[str, Any], split: int
) -> list[tuple[Path, str, str, int]]:
    base = output_root(config) / "lora" / f"split={split}"
    roots = sorted(p for p in base.glob("*/draw_*") if (p / AUDIT_NAME).is_file())
    runs = []
    for root in roots:
        arm, recipe = root.parent.name.split("_")
        runs.append((root, arm, recipe, int(root.name.split("_")[1])))
    return runs


def _fit_checkpoint(root: Path, step: int, cache: CacheArm, evals: Any) -> None:
    stored = torch.load(
        checkpoint_file(root, "ckpt", step), map_location="cpu", weights_only=False
    )
    check_rows(cache, stored, evals)
    x, v = as_numpy(stored["train_embeddings"]), as_numpy(stored["val_embeddings"])
    readout = fit_readout(x, v, cache, evals)
    cases = evals.val_id["case_id"].astype(str).to_numpy()
    head_pred = np.asarray(stored["head_val_logits"]).argmax(axis=1)
    save_path(root / f"mlr_{step}.npz", readout.fits)
    summary = {
        **readout.selection,
        "train_ba": readout.train_ba,
        "head_val_ba": 100.0 * _macro_recall_mean(evals.val_y, head_pred, cases),
        "drift": {"train": drift(x, cache.x), "val": drift(v, evals.val_x)},
    }
    write_json(summary_path(root, step), summary)


def _write_candidate(
    config: dict[str, Any],
    where: tuple[int, int, str],
    root: Path,
    step: int,
    data: Any,
) -> None:
    split, draw, arm = where
    _, names, evals, cache = data
    summary = json.loads(summary_path(root, step).read_text(encoding="utf-8"))
    readout = Readout(load_path(root / f"mlr_{step}.npz"), summary, summary["train_ba"])
    test = torch.load(
        checkpoint_file(root, "test", step), map_location="cpu", weights_only=False
    )
    check_rows(
        cache,
        {"train_y": cache.y, "counts": cache.counts, "test_y": test["test_y"]},
        evals,
    )
    val = as_numpy(
        torch.load(
            checkpoint_file(root, "ckpt", step), map_location="cpu", weights_only=False
        )["val_embeddings"]
    )
    extra = {
        "recipe": root.parent.name.split("_")[1],
        "step": step,
        "source": str(root),
    }
    write_record(
        config,
        (split, draw, arm, "lora"),
        readout,
        (val, as_numpy(test["test_embeddings"])),
        (evals, names, cache.counts, extra),
    )


def sweep_split(config: dict[str, Any], split: int) -> int:
    """Fit every missing checkpoint readout of the split's finished runs; record locked candidates."""
    train_df, names, evals = load_split(config, split)
    lock = load_lock(config)
    fitted = 0
    for root, arm, recipe, draw in _finished_runs(config, split):
        cache = cache_arm(config, (train_df, names), (split, draw, arm))
        for step in CHECKPOINTS:
            if (
                checkpoint_file(root, "ckpt", step).is_file()
                and not summary_path(root, step).is_file()
            ):
                _fit_checkpoint(root, step, cache, evals)
                fitted += 1
        step = lock[split][1] if lock and lock[split][0] == recipe else None
        if (
            step
            and checkpoint_file(root, "test", step).is_file()
            and not record_done(config, split, draw, arm, "lora")
        ):
            _write_candidate(
                config, (split, draw, arm), root, step, (train_df, names, evals, cache)
            )
    return fitted

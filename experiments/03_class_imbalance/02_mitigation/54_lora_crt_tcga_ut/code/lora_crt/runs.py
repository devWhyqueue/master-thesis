"""The fixed candidate's lock, the 60 GPU runs, and the per-shard readout.

The lock keeps exp-52's file format, so exp-52's ``run_task`` extracts test embeddings at step 150
and ``load_lock`` reads it. It is copied from exp-53's committed screening selection, which must be
recipe A at step 150 in every split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from imbalance_benchmark.common import write_json

from centre import N_DRAWS

from efficient_lora import checkpoint_file, study_file
from efficient_lora.readout.mlr import cache_arm, load_split, record_done
from efficient_lora.readout.sweep import (
    _finished_runs,
    _fit_checkpoint,
    _write_candidate,
)
from efficient_lora.selection import SELECTION_NAME, load_lock, summary_path
from efficient_lora.training.recipe import RunSpec

from lora_tcga.screen import read_json

from lora_crt import ARMS, EXP53_ANALYSIS, MAX_STEPS, RECIPE, SPLITS, STEP

__all__ = ["shard", "sweep_shard", "task", "tasks", "write_lock"]


def write_lock(config: dict[str, Any], source: Path = EXP53_ANALYSIS) -> Path:
    """Copy exp-53's selection as this study's lock (idempotent; a different lock raises)."""
    selected = read_json(source)["screening"]["selection"]["selected"]
    expected = {str(s): {"recipe": RECIPE, "step": STEP} for s in SPLITS}
    if selected != expected:
        raise ValueError(f"exp-53 selection {selected} is not A{STEP} in every split")
    path = study_file(config, SELECTION_NAME)
    if path.is_file() and read_json(path)["selected"] != selected:
        raise ValueError(f"selection differs from the existing lock at {path}")
    write_json(path, {"selected": selected, "source": source.name})
    return path


def tasks() -> list[RunSpec]:
    """Every split, draw and arm: one run stopping at step 150 of the 1,200-step schedule."""
    return [
        RunSpec(s, d, a, RECIPE, STEP, (STEP,), MAX_STEPS)
        for s in SPLITS
        for d in range(N_DRAWS)
        for a in ARMS
    ]


def task(config: dict[str, Any], index: int) -> RunSpec:
    """The run of one array index; without the lock no test embeddings would be extracted."""
    if load_lock(config) is None:
        raise ValueError("no lock; run lock first")
    return tasks()[index]


def shard(index: int) -> tuple[int, int]:
    """(split, draw) of a readout array index."""
    return divmod(index, N_DRAWS)


def sweep_shard(config: dict[str, Any], split: int, draw: int) -> int:
    """Balanced MLR at step 150 and the run record, for both arms of one finished shard."""
    train_df, names, evals = load_split(config, split)
    written = 0
    for root, arm, _, d in _finished_runs(config, split):
        if d != draw:
            continue
        cache = cache_arm(config, (train_df, names), (split, d, arm))
        if not summary_path(root, STEP).is_file():
            _fit_checkpoint(root, STEP, cache, evals)
        if checkpoint_file(root, "test", STEP).is_file() and not record_done(
            config, split, d, arm, "lora"
        ):
            data = (train_df, names, evals, cache)
            _write_candidate(config, (split, d, arm), root, STEP, data)
            written += 1
    return written

"""Phase task lists, reuse of finished runs, and test extraction from a restored checkpoint.

A finished run (``audit.json`` present) is never retrained: a later phase whose locked step is
one of its exported checkpoints reuses it, which is how draw 0's screening trajectory serves the
confirmation without a new fit. Its test embeddings are then extracted from the restored adapter,
after a check that the restored encoder reproduces the stored validation embeddings.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from imbalance_benchmark.common import write_json

from centre import N_DRAWS

from mitigation.data import eval_arm, load_shard, resolve_device
from mitigation.images import decode_images

from lora_ablation.heads import check_cached_features, extraction_transform

from efficient_lora import (
    ARMS,
    AUDIT_NAME,
    CHECKPOINTS,
    GATE_DRAWS,
    MAX_STEPS,
    RECIPES,
    SCREEN_ARM,
    SCREEN_DRAW,
    checkpoint_file,
    run_root,
    seeds,
    study_file,
)
from efficient_lora.training.encoder import (
    extract,
    restore_adapter,
    save_test,
    seeded_encoder,
)
from efficient_lora.selection import GATE_NAME, load_lock
from efficient_lora.training.recipe import RunSpec
from efficient_lora.training.train import CHECK_ROWS, device_info, train_run

__all__ = [
    "PHASES",
    "phase_tasks",
    "restore_test",
    "reusable",
    "run_task",
    "stored_spec",
]

PHASES = ("screen", "gate", "confirm")
_SPLITS = (0, 1, 2)


def phase_tasks(config: dict[str, Any], phase: str) -> list[RunSpec]:
    """Every run of a phase, in array-index order; locked phases need the lock (and a passed gate)."""
    if phase == "screen":
        return [
            RunSpec(s, SCREEN_DRAW, SCREEN_ARM, r, MAX_STEPS, CHECKPOINTS)
            for s in _SPLITS
            for r in RECIPES
        ]
    lock = load_lock(config)
    if lock is None:
        raise ValueError("no selection lock; run select first")
    if phase == "confirm" and not _gate_passed(config):
        raise ValueError("the advancement gate did not pass; confirmation is not run")
    keys = (
        [(s, d, SCREEN_ARM) for s in _SPLITS for d in GATE_DRAWS]
        if phase == "gate"
        else [(s, d, a) for s in _SPLITS for d in range(N_DRAWS) for a in ARMS]
    )
    return [RunSpec(s, d, a, lock[s][0], lock[s][1], (lock[s][1],)) for s, d, a in keys]


def _gate_passed(config: dict[str, Any]) -> bool:
    path = study_file(config, GATE_NAME)
    return path.is_file() and bool(
        json.loads(path.read_text(encoding="utf-8"))["passed"]
    )


def stored_spec(root: Path) -> RunSpec | None:
    """The spec of a finished run, or ``None`` if it never finished."""
    path = root / AUDIT_NAME
    if not path.is_file():
        return None
    spec = json.loads(path.read_text(encoding="utf-8"))["spec"]
    return RunSpec(**{**spec, "save_steps": tuple(spec["save_steps"])})


def reusable(stored: RunSpec, spec: RunSpec) -> bool:
    """A finished run serves ``spec`` iff same rows/recipe and ``spec.stop`` is one of its exports."""
    same = stored[:4] == spec[:4]
    return same and spec.stop in stored.save_steps


def run_task(config: dict[str, Any], spec: RunSpec) -> str:
    """Train, reuse, or reuse-and-extract-test one run; returns what happened."""
    root = run_root(config, spec.split, spec.arm, spec.recipe, spec.draw)
    lock = load_lock(config)
    tests = (
        {lock[spec.split][1]} if lock and lock[spec.split][0] == spec.recipe else set()
    )
    stored = stored_spec(root)
    if stored is None:
        train_run(config, spec, tests & set(spec.save_steps))
        return "trained"
    if not reusable(stored, spec):
        raise ValueError(f"finished run at {root} cannot serve {spec}")
    pending = [
        t
        for t in sorted(tests & set(stored.save_steps))
        if not checkpoint_file(root, "test", t).is_file()
    ]
    for step in pending:
        restore_test(config, stored, step)
    return "restored" if pending else "complete"


def _restored(config: dict[str, Any], spec: RunSpec, step: int) -> tuple[Any, ...]:
    """Fresh seeded encoder with the step's adapter, checked against its stored validation rows."""
    root = run_root(config, spec.split, spec.arm, spec.recipe, spec.draw)
    device = resolve_device()
    seed = seeds(spec.split, spec.draw).adapter
    encoder, data_config, _ = seeded_encoder(config, device, seed)
    ckpt = checkpoint_file(root, "ckpt", step)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    restore_adapter(encoder, saved["adapter"])
    shard = load_shard(config, spec.split)
    paths = eval_arm(shard.val_df, shard.classes)[0][:CHECK_ROWS]
    images = decode_images(paths, extraction_transform(data_config))
    again = extract(encoder, images, data_config, device).float()
    stored = saved["val_embeddings"][:CHECK_ROWS].float()
    check_cached_features(stored, again)
    cosine = float(torch.nn.functional.cosine_similarity(stored, again).min())
    return (encoder, data_config, device), shard, root, cosine


def restore_test(config: dict[str, Any], spec: RunSpec, step: int) -> dict[str, Any]:
    """Rebuild the encoder at ``step`` from its saved adapter, verify it, then extract test embeddings."""
    start = time.perf_counter()
    extractor, shard, root, cosine = _restored(config, spec, step)
    seconds = save_test(extractor, shard, root, step)
    report = {
        "step": step,
        "rows": CHECK_ROWS,
        "min_cosine": cosine,
        "test_seconds": seconds,
        "seconds": time.perf_counter() - start,
        **device_info(extractor[2]),
    }
    write_json(root / f"restore_{step}.json", report)
    return report

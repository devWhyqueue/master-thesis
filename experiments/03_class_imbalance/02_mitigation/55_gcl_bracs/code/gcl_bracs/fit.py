"""GPU task: one complete two-stage fit, its features, its classifier and its audit.

Training rows must equal exp-49's cache allocation (exp-52's ``_rows``). Images are decoded with
exp-41's transform and features extracted in BF16 (``forward_embeddings``), as in the diagnostic.
Test features are stored but not scored here: test logits are computed only by ``records`` after
the validation reproduction passed. ``audit.json`` is written last, so an interrupted fit reruns.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import write_json

from mitigation.data import eval_arm, load_shard
from mitigation.images import decode_images, decode_transform
from mitigation.methods import CosineHead, gcl_delta
from mitigation.train import forward_embeddings, head_logits
from mitigation.train.stage1_step import StepModel

from efficient_lora import AUDIT_NAME, seeds
from efficient_lora.readout.mlr import CacheArm, drift, load_split
from efficient_lora.training.encoder import frozen_digest, seeded_encoder
from efficient_lora.training.recipe import RunSpec
from efficient_lora.training.train import _rows, device_info

from gcl_bracs import (
    MAX_STEPS,
    SCALE,
    STAGE1_SIGMA,
    STAGE2_SIGMA,
    STEPS,
    Run,
    run_root,
)
from gcl_bracs.method import multiplier, train_stage1, train_stage2

__all__ = ["FEATURES", "HEAD", "fit_run", "score"]

FEATURES = "features.pt"
HEAD = "head.pt"


def score(
    head: CosineHead, embeddings: torch.Tensor, y: np.ndarray, cases: np.ndarray
) -> float:
    """Patient-macro BA (%) of a cosine head without noise."""
    predictions = head_logits(head, embeddings, SCALE).argmax(axis=1)
    return 100.0 * _macro_recall_mean(y, predictions, cases)


def _model(
    config: dict[str, Any], arm: CacheArm, run: Run
) -> tuple[StepModel, dict[str, Any]]:
    """Seeded LoRA encoder and cosine head over the resident training images."""
    seed = seeds(run.split, run.draw)
    device = torch.device("cuda")
    encoder, data, width = seeded_encoder(config, device, seed.adapter)
    torch.manual_seed(seed.head)
    head = CosineHead(width, len(arm.counts)).to(device)
    images = decode_images(arm.paths, decode_transform(data)).to(device)
    labels = torch.from_numpy(arm.y).to(device)
    return StepModel(
        encoder, head, images, labels, tuple(data["mean"]), tuple(data["std"])
    ), data


def _features(
    model: StepModel, images: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    context = (model.mean, model.std, model.images.device)
    features = {
        "train": forward_embeddings(model.encoder, model.images, *context),
        **{
            k: forward_embeddings(model.encoder, v, *context) for k, v in images.items()
        },
    }
    if not all(torch.isfinite(x).all() for x in features.values()):
        raise ValueError("nonfinite embeddings")
    return features


def _allocation(
    config: dict[str, Any], run: Run
) -> tuple[CacheArm, Any, list[list[str]]]:
    """Training rows (checked against the cache) and evaluation paths (checked against the records)."""
    shard = load_shard(config, run.split)
    _, _, evals = load_split(config, run.split)
    arm = _rows(config, shard, RunSpec(*run, "gcl", STEPS, (STEPS,), MAX_STEPS))
    (val_paths, val_y), (test_paths, test_y) = (
        eval_arm(frame, shard.classes) for frame in (shard.val_df, shard.test_df)
    )
    if not (
        np.array_equal(val_y, evals.val_y) and np.array_equal(test_y, evals.test_y)
    ):
        raise ValueError("evaluation rows differ from the record partition")
    return arm, evals, [val_paths, test_paths]


def _exporter(
    model: StepModel,
    data: dict[str, Any],
    where: tuple[Path, CacheArm, Any, list[list[str]]],
) -> tuple[Callable[[int], None], dict[str, torch.Tensor]]:
    """Export callback storing every partition's features in ``features.pt`` and in the returned dict."""
    root, arm, evals, (val_paths, test_paths) = where
    transform = decode_transform(data)
    images = {"validation": decode_images(val_paths, transform)}
    stored: dict[str, torch.Tensor] = {}

    def export(step: int) -> None:
        """Extract train, validation and test features after the last update."""
        images["test"] = decode_images(test_paths, transform)
        stored.update(_features(model, images))
        labels = {"train_y": arm.y, "val_y": evals.val_y, "test_y": evals.test_y}
        torch.save(
            {**stored, **labels, "step": step, "counts": arm.counts}, root / FEATURES
        )

    return export, stored


def fit_run(config: dict[str, Any], run: Run) -> str:
    """Train stage one, extract every partition at step 25, train stage two, write the audit."""
    root = run_root(config, run)
    if (root / AUDIT_NAME).is_file():
        return "complete"
    start = time.perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    arm, evals, paths = _allocation(config, run)
    model, data = _model(config, arm, run)
    export, stored = _exporter(model, data, (root, arm, evals, paths))
    digest = frozen_digest(model.encoder)
    stage1 = train_stage1(model, arm.counts, run, export)
    seconds = time.perf_counter() - start
    if frozen_digest(model.encoder) != digest:
        raise ValueError("frozen Virchow2 weights changed during training")
    head = train_stage2(stored["train"], (arm.y, arm.counts), config, run)
    torch.save(head.state_dict(), root / HEAD)
    audit = _audit(run, stage1, digest, (head, stored, arm, evals), seconds)
    write_json(root / AUDIT_NAME, audit)
    return "trained"


def _audit(
    run: Run, stage1: Any, digest: str, fitted: tuple[Any, ...], seconds: float
) -> dict[str, Any]:
    head, stored, arm, evals = fitted
    gaps = torch.as_tensor(gcl_delta(arm.counts), dtype=torch.float32)
    val_cases = evals.val_id["case_id"].astype(str).to_numpy()
    return {
        "run": run._asdict(),
        "seeds": seeds(run.split, run.draw)._asdict(),
        "multiplier": {
            "stage1": float(multiplier(gaps, STAGE1_SIGMA)),
            "stage2": float(multiplier(gaps, STAGE2_SIGMA)),
        },
        "frozen_sha256": digest,
        "gradient": {
            "lora_tensors": stage1.probe.tensors,
            "active_first": stage1.probe.active[0],
            "active_last": stage1.probe.active[-1],
        },
        "updates": len(stage1.losses),
        "loss_finite": bool(np.isfinite(stage1.losses).all()),
        "loss": {"first": stage1.losses[0], "last": stage1.losses[-1]},
        "train_ba": score(head, stored["train"], arm.y, arm.cases),
        "val_ba": score(head, stored["validation"], evals.val_y, val_cases),
        "val_cosine": drift(stored["validation"].double().numpy(), evals.val_x)[
            "mean_cosine"
        ],
        "stage1_seconds": seconds,
        **device_info(torch.device("cuda")),
    }

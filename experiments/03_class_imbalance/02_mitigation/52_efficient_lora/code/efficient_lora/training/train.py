"""GPU stage: one LoRA run of one recipe, checkpoint extraction, and test embeddings after the lock.

Training rows, sampler and CE step are exp-41's (``train_arm``, ``build_loss_step``, the
fixed-step loop); images are decoded once with the cache's bicubic transform and stay resident.
Test embeddings are extracted only for the locked (recipe, step) of the split. ``audit.json`` is
written last, so an interrupted run is retrained and a finished one skipped.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
from imbalance_benchmark.common import write_json

from mitigation.data import ImageShard, eval_arm, load_shard, resolve_device, train_arm
from mitigation.images import decode_images
from mitigation.methods import sample_weights
from mitigation.train import head_logits
from mitigation.train.audit import audited_step
from mitigation.train.stage1_step import StepModel, build_loss_step

from prevalence import patients_per_class

from lora_ablation.heads import extraction_transform

from efficient_lora import (
    AUDIT_NAME,
    BATCH_SIZE,
    RECIPES,
    checkpoint_file,
    run_root,
    seeds,
)
from efficient_lora.readout.mlr import CacheArm, cache_arm
from efficient_lora.training.encoder import (
    GradientProbe,
    adapter_digest,
    adapter_state,
    check_zero_update,
    extract,
    frozen_digest,
    save_test,
    seeded_encoder,
)
from efficient_lora.training.recipe import (
    Loop,
    RunSpec,
    build_head,
    make_optimizer,
    train_segments,
)

__all__ = ["CHECK_ROWS", "Session", "device_info", "train_run"]

CHECK_ROWS = 32


class Session(NamedTuple):
    """The live encoder, head and resident images of one run."""

    encoder: nn.Module
    head: nn.Module
    data_config: dict[str, Any]
    device: torch.device
    images: torch.Tensor
    val_images: torch.Tensor
    val_y: np.ndarray


def device_info(device: torch.device) -> dict[str, Any]:
    """GPU name and peak allocated memory (MB) of this process."""
    if device.type != "cuda":
        return {"device": "cpu", "peak_gpu_mb": None}
    peak = torch.cuda.max_memory_allocated() / 2**20
    return {"device": torch.cuda.get_device_name(device), "peak_gpu_mb": peak}


def _rows(config: dict[str, Any], shard: ImageShard, spec: RunSpec) -> CacheArm:
    """Cache allocation of the run's rows; must equal exp-41's image-path allocation exactly."""
    manifest = (shard.train_df, shard.classes)
    arm = cache_arm(config, manifest, (spec.split, spec.draw, spec.arm))
    g = patients_per_class(config)
    paths, y, counts = train_arm(shard, spec.split, spec.draw, g, spec.arm)
    same = np.array_equal(y, arm.y) and np.array_equal(counts, arm.counts)
    if paths != arm.paths or not same:
        raise ValueError("exp-41 training rows differ from the cache allocation")
    return arm


def _save_checkpoint(session: Session, arm: CacheArm, root: Path, step: int) -> float:
    start = time.perf_counter()
    encoder, head, device = session.encoder, session.head, session.device
    val = extract(encoder, session.val_images, session.data_config, device)
    train = extract(encoder, session.images, session.data_config, device)
    payload = {
        "step": step,
        "train_embeddings": train,
        "train_y": arm.y,
        "counts": arm.counts,
        "val_embeddings": val,
        "val_y": session.val_y,
        "head_val_logits": head_logits(head, val.to(device), None),
        "adapter": adapter_state(encoder),
        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
    }
    torch.save(payload, checkpoint_file(root, "ckpt", step))
    return time.perf_counter() - start


def _session(
    config: dict[str, Any], shard: ImageShard, spec: RunSpec, arm: CacheArm
) -> Session:
    device = resolve_device()
    seed = seeds(spec.split, spec.draw).adapter
    encoder, data_config, dim = seeded_encoder(config, device, seed)
    transform = extraction_transform(data_config)
    val_paths, val_y = eval_arm(shard.val_df, shard.classes)
    head = build_head(config, spec, dim, len(shard.classes)).to(device)
    images = decode_images(arm.paths, transform).to(device)
    val_images = decode_images(val_paths, transform)
    return Session(encoder, head, data_config, device, images, val_images, val_y)


def _prepare(
    session: Session, arm: CacheArm, audit: dict[str, Any]
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Zero-update cache check, initial digests, and the CE step over resident images."""
    index = np.unique(np.linspace(0, len(arm.y) - 1, num=CHECK_ROWS).astype(int))
    cached = torch.from_numpy(arm.x[index]).float()
    context = (session.data_config, session.device)
    images = session.images[index].cpu()
    audit["zero_update"] = check_zero_update(session.encoder, images, cached, context)
    audit["adapter_init_sha256"] = adapter_digest(session.encoder)
    audit["frozen_sha256"] = frozen_digest(session.encoder)
    mean, std = tuple(session.data_config["mean"]), tuple(session.data_config["std"])
    y_t = torch.from_numpy(arm.y).to(session.device)
    model = StepModel(session.encoder, session.head, session.images, y_t, mean, std)
    sampler_seed = audit["seeds"]["sampler"]
    generator = torch.Generator(device=session.device).manual_seed(sampler_seed)
    return build_loss_step(
        "ce", 0.0, model, session.device, (None, None, None, None), generator
    )


def _exporter(
    session: Session,
    where: tuple[CacheArm, ImageShard, Path],
    timing: dict[str, float],
    tests: set[int],
) -> Callable[[int], None]:
    arm, shard, root = where
    extractor = (session.encoder, session.data_config, session.device)

    def export(step: int) -> None:
        """Save the step's checkpoint, and its test embeddings if the step is locked."""
        timing["extract_seconds"] += _save_checkpoint(session, arm, root, step)
        if step in tests:
            timing["extract_seconds"] += save_test(extractor, shard, root, step)

    return export


def _final_checks(
    session: Session, audit: dict[str, Any], probe: GradientProbe
) -> None:
    if frozen_digest(session.encoder) != audit["frozen_sha256"]:
        raise ValueError("frozen Virchow2 weights changed during training")
    if not probe.active or probe.active[-1] != probe.tensors:
        raise ValueError(
            f"LoRA tensors without gradient: {probe.active[-1:]} of {probe.tensors}"
        )
    first, last = probe.active[0], probe.active[-1]
    audit["gradient"] = {
        "lora_tensors": probe.tensors,
        "active_first": first,
        "active_last": last,
    }


def _loop(session: Session, arm: CacheArm, spec: RunSpec) -> tuple[Loop, GradientProbe]:
    optimizer, scheduler = make_optimizer(
        session.encoder, session.head, RECIPES[spec.recipe], spec.max_steps
    )
    probe = GradientProbe(session.encoder, optimizer)
    weights = sample_weights(arm.y, len(arm.counts), "power", 0.0)
    generator = torch.Generator().manual_seed(seeds(spec.split, spec.draw).sampler)
    return Loop(weights, optimizer, scheduler, generator), probe


def _new_audit(spec: RunSpec) -> dict[str, Any]:
    return {
        "spec": spec._asdict(),
        "seeds": seeds(spec.split, spec.draw)._asdict(),
        "recipe": RECIPES[spec.recipe]._asdict(),
    }


def train_run(config: dict[str, Any], spec: RunSpec, tests: set[int]) -> dict[str, Any]:
    """Train one run, export its checkpoints (and test for ``tests``), write and return the audit."""
    start = time.perf_counter()
    root = run_root(config, spec.split, spec.arm, spec.recipe, spec.draw)
    root.mkdir(parents=True, exist_ok=True)
    shard = load_shard(config, spec.split)
    arm = _rows(config, shard, spec)
    session = _session(config, shard, spec, arm)
    audit = _new_audit(spec)
    step = _prepare(session, arm, audit)
    step, recorder = audited_step(
        step, session.encoder, session.head, BATCH_SIZE, audit
    )
    loop, probe = _loop(session, arm, spec)
    timing = {"extract_seconds": 0.0}
    export = _exporter(session, (arm, shard, root), timing, tests)
    stops = sorted(set(spec.save_steps) | {spec.stop})
    timing["train_seconds"] = train_segments(stops, step, loop, export)
    recorder.finish(arm.y, len(arm.counts))  # type: ignore[union-attr]
    _final_checks(session, audit, probe)
    seconds = time.perf_counter() - start
    audit.update({**timing, "seconds": seconds, **device_info(session.device)})
    write_json(root / AUDIT_NAME, audit)
    return audit

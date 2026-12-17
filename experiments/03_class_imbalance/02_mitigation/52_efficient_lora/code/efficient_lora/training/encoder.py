"""Seeded LoRA encoder, cache-matched FP16 extraction, and adapter checkpoint restoration.

Extraction follows the pretrained cache recipe (bicubic resize, FP16 autocast, CLS plus mean
patch token, via exp-45's ``direct_features``); gradient-based training keeps exp-40's BF16
autocast. The zero-update check reuses exp-45's cache tolerances.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from peft import PeftModel

from mitigation.data import ImageShard, eval_arm
from mitigation.encoder import load_lora_encoder
from mitigation.images import decode_images

from lora_ablation.heads import (
    check_cached_features,
    direct_features,
    extraction_transform,
)

from efficient_lora import checkpoint_file

__all__ = [
    "EXTRACT_BATCH",
    "GradientProbe",
    "adapter_digest",
    "adapter_state",
    "check_zero_update",
    "extract",
    "frozen_digest",
    "restore_adapter",
    "save_test",
    "seeded_encoder",
]

EXTRACT_BATCH = 256


def seeded_encoder(
    config: dict[str, Any], device: torch.device, seed: int
) -> tuple[PeftModel, dict[str, Any], int]:
    """exp-40's LoRA-wrapped Virchow2, with adapter initialization drawn from ``seed`` only."""
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return load_lora_encoder(config, device)


def extract(
    encoder: nn.Module,
    images: torch.Tensor,
    data_config: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    """FP16 pooled features of uint8 images in evaluation mode, returned as an FP16 CPU tensor."""
    was_training = encoder.training
    encoder.eval()
    rows = [
        direct_features(
            encoder, images[start : start + EXTRACT_BATCH], data_config, device
        )
        for start in range(0, len(images), EXTRACT_BATCH)
    ]
    encoder.train(was_training)
    return torch.cat(rows).to(torch.float16)


def check_zero_update(
    encoder: nn.Module,
    images: torch.Tensor,
    cached: torch.Tensor,
    context: tuple[dict[str, Any], torch.device],
) -> dict[str, float]:
    """Adapter-wrapped features before any update must match the pretrained cache (exp-45 tolerances)."""
    direct = extract(encoder, images, *context).float()
    reference = cached.float()
    check_cached_features(reference, direct)
    cosine = torch.nn.functional.cosine_similarity(reference, direct)
    relative = (reference - direct).norm(dim=1) / direct.norm(dim=1)
    return {
        "rows": len(images),
        "min_cosine": float(cosine.min()),
        "max_rel_l2": float(relative.max()),
    }


def _digest(named: list[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in named:
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def frozen_digest(encoder: nn.Module) -> str:
    """SHA-256 of every frozen (non-trainable) encoder parameter, to prove the base never moved."""
    return _digest(
        [(n, p) for n, p in encoder.named_parameters() if not p.requires_grad]
    )


def adapter_state(encoder: nn.Module) -> dict[str, torch.Tensor]:
    """CPU copies of the LoRA tensors only (the base weights are pinned and never saved)."""
    return {
        k: v.detach().cpu().clone()
        for k, v in encoder.state_dict().items()
        if "lora_" in k
    }


def adapter_digest(encoder: nn.Module) -> str:
    """SHA-256 of the adapter tensors, identical across recipes of a (split, draw) at step zero."""
    return _digest(sorted(adapter_state(encoder).items()))


def restore_adapter(encoder: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load saved LoRA tensors into a fresh adapter; any missing or foreign key raises."""
    expected = set(adapter_state(encoder))
    if set(state) != expected:
        raise ValueError(f"adapter keys differ: {sorted(set(state) ^ expected)[:5]}")
    result = encoder.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"unexpected adapter keys: {result.unexpected_keys[:5]}")


class GradientProbe:
    """Optimizer pre-step hook: per update, how many LoRA tensors carry a finite nonzero gradient."""

    def __init__(self, encoder: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        self._params = [
            p for n, p in encoder.named_parameters() if p.requires_grad and "lora_" in n
        ]
        if not self._params or any(
            "lora_" not in n for n, p in encoder.named_parameters() if p.requires_grad
        ):
            raise ValueError(
                "trainable encoder tensors must be exactly the LoRA adapters"
            )
        self.active: list[int] = []
        optimizer.register_step_pre_hook(self._record)

    @property
    def tensors(self) -> int:
        """Number of LoRA tensors under the probe."""
        return len(self._params)

    def _record(self, *_: object) -> None:
        grads = [p.grad for p in self._params]
        if any(g is not None and not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError("nonfinite LoRA gradient")
        self.active.append(
            sum(int(g is not None and bool(g.abs().sum() > 0)) for g in grads)
        )


def save_test(
    extractor: tuple[nn.Module, dict[str, Any], torch.device],
    shard: ImageShard,
    root: Path,
    step: int,
) -> float:
    """Extract and store the locked step's test embeddings; returns seconds spent."""
    start = time.perf_counter()
    encoder, data_config, device = extractor
    paths, test_y = eval_arm(shard.test_df, shard.classes)
    images = decode_images(paths, extraction_transform(data_config))
    embeddings = extract(encoder, images, data_config, device)
    payload = {"step": step, "test_embeddings": embeddings, "test_y": test_y}
    torch.save(payload, checkpoint_file(root, "test", step))
    return time.perf_counter() - start

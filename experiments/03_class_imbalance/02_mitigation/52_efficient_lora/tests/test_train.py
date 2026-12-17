"""Seeded adapters, restoration, gradient probe, segmented cosine schedule, heads and optimizer groups."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from decodability.linear import LinearFitResult

from mitigation.encoder import pool_tokens
from mitigation.methods import sample_weights

from intended.lam import save_path

import efficient_lora.training.recipe as train_module
from efficient_lora import MAX_STEPS, RECIPES, seeds
from efficient_lora.training.encoder import (
    GradientProbe,
    adapter_digest,
    adapter_state,
    extract,
    frozen_digest,
    restore_adapter,
    seeded_encoder,
)
from efficient_lora.training.recipe import Loop, RunSpec, build_head, make_optimizer, train_segments

CPU = torch.device("cpu")
CONFIG: dict = {"mitigation": {"perf": {"grad_checkpointing": False}}}


def _images(n: int = 6) -> torch.Tensor:
    return torch.randint(0, 255, (n, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))


def _step(encoder: torch.nn.Module, head: torch.nn.Module, images: torch.Tensor, config: dict):
    y = torch.arange(len(images)) % 3
    mean, std = torch.tensor(config["mean"]).view(1, -1, 1, 1), torch.tensor(config["std"]).view(1, -1, 1, 1)

    def step(idx: torch.Tensor) -> torch.Tensor:
        x = (images[idx].float() / 255 - mean) / std
        return F.cross_entropy(head(pool_tokens(encoder(x))), y[idx])

    return step


def _fresh(seed: int = 1):
    encoder, data_config, dim = seeded_encoder(CONFIG, CPU, seed)
    torch.manual_seed(seed)
    head = torch.nn.Linear(dim, 3)
    return encoder, data_config, head


def test_adapter_initialization_is_seeded(tiny_vit: None) -> None:
    first, second, other = (seeded_encoder(CONFIG, CPU, s)[0] for s in (5, 5, 6))
    assert adapter_digest(first) == adapter_digest(second) != adapter_digest(other)
    assert all(not v.any() for k, v in adapter_state(first).items() if "lora_B" in k)


def test_zero_update_adapter_is_identity(tiny_vit: None) -> None:
    encoder, data_config, _ = _fresh()
    with encoder.disable_adapter():
        base = extract(encoder, _images(), data_config, CPU)
    assert torch.equal(extract(encoder, _images(), data_config, CPU), base)


def _train(encoder, head, data_config, steps: list[int]) -> GradientProbe:
    optimizer, scheduler = make_optimizer(encoder, head, RECIPES["A"])
    probe = GradientProbe(encoder, optimizer)
    images = _images()
    weights = sample_weights(np.arange(6) % 3, 3, "power", 0.0)
    loop = Loop(weights, optimizer, scheduler, torch.Generator().manual_seed(0))
    train_segments(steps, _step(encoder, head, images, data_config), loop, lambda _: None)
    return probe


def test_training_moves_only_adapters_and_restores(tiny_vit: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "BATCH_SIZE", 4)
    encoder, data_config, head = _fresh()
    frozen = frozen_digest(encoder)
    probe = _train(encoder, head, data_config, [3])
    assert frozen_digest(encoder) == frozen
    assert probe.active[0] < probe.tensors and probe.active[-1] == probe.tensors
    restored, _, _ = _fresh()
    restore_adapter(restored, adapter_state(encoder))
    assert torch.equal(extract(restored, _images(), data_config, CPU), extract(encoder, _images(), data_config, CPU))
    with pytest.raises(ValueError):
        restore_adapter(restored, {"foreign.lora_A": torch.zeros(1)})


def test_segments_follow_one_cosine_trajectory(tiny_vit: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_module, "BATCH_SIZE", 4)
    runs = []
    for steps in ([1, 3, 4], [4]):
        encoder, data_config, head = _fresh()
        _train(encoder, head, data_config, steps)
        runs.append(adapter_state(encoder) | {f"head.{k}": v for k, v in head.state_dict().items()})
    assert runs[0].keys() == runs[1].keys()
    assert all(torch.allclose(runs[0][k], runs[1][k], atol=1e-6) for k in runs[0])


def test_optimizer_groups_and_schedule(tiny_vit: None) -> None:
    encoder, _, head = _fresh()
    optimizer, scheduler = make_optimizer(encoder, head, RECIPES["B"])
    assert [g["lr"] for g in optimizer.param_groups] == [1e-5, 1e-4]
    assert scheduler.T_max == MAX_STEPS
    assert all(g["weight_decay"] == 1e-4 for g in optimizer.param_groups)


def test_heads_are_seeded_or_copied_from_frozen_ce(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coef, intercept = np.arange(12.0).reshape(3, 4), np.array([1.0, 2.0, 3.0])
    fits = [LinearFitResult(coef * i, intercept * i, 0.1 * i, 10.0 / i, "lbfgs", "float64", 1e-8, 1e-8, 100, 5, 0.5, True, False) for i in (1, 2)]
    save_path(tmp_path / "ce_path.npz", fits)
    (tmp_path / "lambda.json").write_text(json.dumps({"selected_index": 1}))
    monkeypatch.setattr(train_module, "frozen_dir", lambda *_: tmp_path)
    spec_a, spec_b = (RunSpec(1, 2, "r100", r, 150, (150,)) for r in ("A", "B"))
    first, second = build_head({}, spec_a, 4, 3), build_head({}, spec_a, 4, 3)
    assert torch.equal(first.weight, second.weight)
    assert seeds(1, 2).head == 530_102 and seeds(1, 2).sampler == 2
    copied = build_head({}, spec_b, 4, 3)
    assert torch.equal(copied.weight, torch.tensor(coef * 2, dtype=torch.float32))
    assert torch.equal(copied.bias, torch.tensor(intercept * 2, dtype=torch.float32))

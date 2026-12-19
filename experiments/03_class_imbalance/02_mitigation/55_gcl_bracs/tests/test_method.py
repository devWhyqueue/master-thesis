"""Cloud normalization and clipping, mixup, both training stages on toy data."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from mitigation.methods import CosineHead, gcl_delta, sample_weights
from mitigation.train.stage1_step import StepModel

from efficient_lora.training.encoder import adapter_state, frozen_digest

from gcl_bracs import STEPS, Run, tasks
from gcl_bracs.method import Mixup, clouded_logits, mix, multiplier, train_stage1, train_stage2


def test_matched_multipliers_at_the_bracs_gap() -> None:
    gaps = torch.as_tensor(gcl_delta(np.array([1730.0, 400.0, 17.0])), dtype=torch.float32)
    assert float(gaps.max()) == pytest.approx(math.log(1730 / 17))
    assert float(multiplier(gaps, 0.05)) == pytest.approx(0.693, abs=5e-4)
    assert float(multiplier(gaps, 0.01)) == pytest.approx(0.139, abs=5e-4)


def test_cloud_is_normalized_clipped_and_one_sided() -> None:
    gaps = torch.tensor([0.0, 1.0, 2.0])
    cosine = torch.zeros(200_000, 3)
    logits = clouded_logits(cosine, gaps, torch.Generator().manual_seed(0), 0.05)
    shift = -logits / 30
    bound = 3 * 0.05 * 2.0
    assert torch.all(shift[:, 0] == 0)
    assert torch.all(shift >= 0)
    assert float(shift[:, 2].max()) == pytest.approx(bound)
    assert float(shift[:, 1].max()) == pytest.approx(bound / 2)
    assert float(shift[:, 2].mean()) < bound / 3


def test_balanced_counts_give_no_cloud_and_uniform_cben() -> None:
    counts = np.full(7, 459.0)
    gaps = torch.as_tensor(gcl_delta(counts), dtype=torch.float32)
    cosine = torch.rand(64, 7) * 2 - 1
    logits = clouded_logits(cosine, gaps, torch.Generator().manual_seed(1), 0.05)
    assert torch.equal(logits, 30.0 * cosine)
    y = np.repeat(np.arange(7), 459)
    weights = sample_weights(y, 7, "gcl", delta=gcl_delta(counts), a=0.9999, b=1e-5)
    assert np.allclose(weights, 1 / len(y))


def _mixup(seed: int) -> Mixup:
    return Mixup(torch.Generator().manual_seed(seed), np.random.default_rng(seed))


def test_mixup_mixes_images_and_targets_with_one_coefficient() -> None:
    batch = torch.randn(8, 3, 2, 2)
    labels = torch.arange(8) % 3
    mixed, targets = mix(batch, labels, 3, _mixup(17_001))
    again, same = mix(batch, labels, 3, _mixup(17_001))
    assert torch.equal(mixed, again) and torch.equal(targets, same)
    assert torch.allclose(targets.sum(1), torch.ones(8))
    order = torch.randperm(8, generator=torch.Generator().manual_seed(17_001))
    fraction = float(np.random.default_rng(17_001).beta(1, 1))
    assert torch.allclose(mixed, fraction * batch + (1 - fraction) * batch[order])


class _Toy(nn.Module):
    """Frozen projection to six 4-d tokens plus one trainable LoRA-named matrix."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.base = nn.Linear(48, 24).requires_grad_(False)
        self.lora_A = nn.Parameter(torch.zeros(4, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.base(x.flatten(1)).view(len(x), 6, 4)
        return tokens + tokens @ self.lora_A


def _stage1(counts: list[int]) -> tuple[nn.Module, list[float], int]:
    y = np.repeat(np.arange(len(counts)), counts)
    encoder = _Toy()
    torch.manual_seed(1)
    head = CosineHead(8, len(counts))
    generator = torch.Generator().manual_seed(2)
    images = torch.randint(0, 256, (len(y), 3, 4, 4), dtype=torch.uint8, generator=generator)
    model = StepModel(encoder, head, images, torch.from_numpy(y), (0.5,) * 3, (0.25,) * 3)
    exported: list[int] = []
    result = train_stage1(model, np.asarray(counts), Run(0, 1, "r100"), exported.append)
    assert exported == [STEPS]
    return encoder, result.losses, result.probe.active[-1]


def test_stage1_moves_only_lora_and_is_deterministic() -> None:
    frozen = frozen_digest(_Toy())
    encoder, losses, active = _stage1([40, 10, 2])
    again, _, _ = _stage1([40, 10, 2])
    assert frozen_digest(encoder) == frozen
    assert active == 1 and len(losses) == STEPS and np.isfinite(losses).all()
    assert not torch.equal(encoder.lora_A, torch.zeros(4, 4))
    assert torch.equal(adapter_state(encoder)["lora_A"], adapter_state(again)["lora_A"])


def test_stage2_is_deterministic_for_one_allocation() -> None:
    config = {
        "mitigation": {
            "gcl": {"s": 30, "a": 0.9999, "b": 1e-5},
            "train": {"stage2": {"batch_size": 32, "steps": 20, "lr": 1e-2, "weight_decay": 0.0}},
        }
    }
    counts = np.array([30, 10, 3])
    y = np.repeat(np.arange(3), counts)
    embeddings = torch.randn(len(y), 8, generator=torch.Generator().manual_seed(3)).half()
    first = train_stage2(embeddings, (y, counts), config, Run(1, 2, "r100"))
    second = train_stage2(embeddings, (y, counts), config, Run(1, 2, "r100"))
    other = train_stage2(embeddings, (y, counts), config, Run(1, 3, "r100"))
    assert torch.equal(first.weight, second.weight)
    assert not torch.equal(first.weight, other.weight)


def test_tasks_cover_the_design_and_reproduction_indices() -> None:
    runs = tasks()
    assert len(runs) == len(set(runs)) == 60
    indices = [i for i, r in enumerate(runs) if r.arm == "r100" and r.draw in (1, 2)]
    assert indices[:2] == [3, 5] and indices[2:4] == [23, 25] and indices[4:] == [43, 45]

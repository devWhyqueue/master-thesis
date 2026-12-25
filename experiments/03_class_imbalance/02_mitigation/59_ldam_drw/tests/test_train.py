"""LDAM loss against the authors' code and Algorithm 1, and the two-stage reweighting schedule."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from lora_ablation.heads import make_optimizer
from mitigation import TrainHParams
from mitigation.methods import draw_indices
from mitigation.train import head_logits

from intended.fit_lr import ArmData

from ldam_readout.loss import inverse_weights, ldam_loss, margins
from ldam_readout.train import Recipe, new_head, train_head

COUNTS = np.array([200, 20, 2])
HPARAMS = TrainHParams(16, 10, 0.01, 1e-4)


def _arm(counts: np.ndarray = COUNTS) -> ArmData:
    y = np.repeat(np.arange(3), counts)
    x = np.eye(3, 5)[y] + np.random.default_rng(0).normal(size=(len(y), 5))
    return ArmData("r100", x, y, counts)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    cosine = torch.rand(12, 3, dtype=torch.float64) * 2 - 1
    return cosine.requires_grad_(), torch.arange(12) % 3


def _authors_loss(
    x: torch.Tensor, target: torch.Tensor, max_m: float, weight: torch.Tensor | None
) -> torch.Tensor:
    """CPU port of ``LDAMLoss`` from github.com/kaidic/LDAM-DRW (losses.py), s = 30."""
    m_list = 1.0 / np.sqrt(np.sqrt(COUNTS))
    m_list = torch.tensor(m_list * (max_m / np.max(m_list)))
    index = torch.zeros_like(x, dtype=torch.bool)
    index.scatter_(1, target.view(-1, 1), True)
    batch_m = torch.matmul(m_list[None, :], index.double().transpose(0, 1))
    output = torch.where(index, x - batch_m.view((-1, 1)), x)
    return F.cross_entropy(30 * output, target, weight=weight)


@pytest.mark.parametrize("weighted", [False, True])
def test_loss_and_gradient_equal_the_authors_code(weighted: bool) -> None:
    cosine, y = _batch()
    weight = inverse_weights(COUNTS).double() if weighted else None
    own = ldam_loss(cosine, y, margins(COUNTS, 0.5).double(), 30.0, weight)
    reference = _authors_loss(cosine, y, 0.5, weight)
    torch.testing.assert_close(own, reference, rtol=1e-6, atol=0)
    gradients = (torch.autograd.grad(loss, cosine)[0] for loss in (own, reference))
    torch.testing.assert_close(*gradients, rtol=1e-5, atol=1e-8)


def test_margins_follow_the_fourth_root_and_peak_at_the_rarest_class() -> None:
    found = margins(COUNTS, 0.5).numpy()
    np.testing.assert_allclose(found, 0.5 * (2 / COUNTS) ** 0.25, rtol=1e-6)
    assert found.max() == found[2] == pytest.approx(0.5)
    np.testing.assert_allclose(margins(np.array([7, 7]), 0.3), 0.3, rtol=1e-6)


def test_zero_margin_without_weights_is_scaled_cosine_cross_entropy() -> None:
    cosine, y = _batch()
    found = ldam_loss(cosine, y, margins(COUNTS, 0.0), 30.0)
    torch.testing.assert_close(found, F.cross_entropy(30 * cosine, y))


def test_weighted_gradient_is_the_rescaled_step_of_algorithm_one() -> None:
    cosine, y = _batch()
    delta = margins(COUNTS, 0.5).double()
    own = ldam_loss(cosine, y, delta, 30.0, inverse_weights(COUNTS).double())
    found = torch.autograd.grad(own, cosine)[0]
    rate = 1 / torch.tensor(COUNTS, dtype=torch.float64)[y]
    each = [ldam_loss(cosine[[i]], y[[i]], delta, 30.0) for i in range(len(y))]
    batch_loss = (rate * torch.stack(each)).sum() / len(y)
    step = torch.autograd.grad(batch_loss, cosine)[0] / rate.sum()
    torch.testing.assert_close(found, step * len(y), rtol=1e-5, atol=1e-8)


def _oracle(arm: ArmData, max_m: float, switch: int) -> torch.Tensor:
    """One plain loop whose loss turns weighted at update ``switch``."""
    x, y = torch.from_numpy(arm.x).float(), torch.from_numpy(arm.y)
    head = new_head(5, 3, 7)
    optimizer, scheduler = make_optimizer(head, HPARAMS)
    generator = torch.Generator().manual_seed(1)
    for update in range(HPARAMS.steps):
        uniform = np.full(len(y), 1 / len(y))
        rows = draw_indices(uniform, HPARAMS.batch_size, generator)
        weight = inverse_weights(arm.counts) if update >= switch else None
        optimizer.zero_grad()
        delta = margins(arm.counts, max_m)
        ldam_loss(head(x[rows]), y[rows], delta, 30.0, weight).backward()
        optimizer.step()
        scheduler.step()
    return head.weight.detach()


@pytest.mark.parametrize(("start", "switch"), [(0.0, 0), (0.6, 6), (1.0, 10)])
def test_reweighting_starts_at_the_requested_update(start: float, switch: int) -> None:
    arm = _arm()
    head = train_head(arm, Recipe(HPARAMS, 0.5, start), (1, 7))
    torch.testing.assert_close(head.weight.detach(), _oracle(arm, 0.5, switch))
    again = train_head(arm, Recipe(HPARAMS, 0.5, start), (1, 7))
    assert torch.equal(head.weight, again.weight)


def test_start_matters_only_under_imbalance() -> None:
    for counts, equal in ((COUNTS, False), (np.array([20, 20, 20]), True)):
        early, late = (
            train_head(_arm(counts), Recipe(HPARAMS, 0.5, start), (1, 7)).weight
            for start in (0.0, 1.0)
        )
        assert torch.allclose(early, late, atol=1e-5) is equal


def test_stored_logits_are_scaled_cosines_without_margin() -> None:
    arm = _arm()
    head = train_head(arm, Recipe(HPARAMS, 0.5, 0.6), (1, 7))
    found = head_logits(head, torch.from_numpy(arm.x), 30.0)
    w = head.weight.detach().numpy()
    unit_x = arm.x / np.linalg.norm(arm.x, axis=1, keepdims=True)
    cosine = unit_x @ (w / np.linalg.norm(w, axis=1, keepdims=True)).T
    np.testing.assert_allclose(found, 30 * cosine, atol=1e-4)

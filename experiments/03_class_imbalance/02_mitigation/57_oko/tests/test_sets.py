"""Set sampling and the exact reduction of the OKO set loss to a logistic regression on set means."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from decodability.linear import fit_multinomial_logistic
from imbalance_benchmark.modeling.oko import oko_set_loss

from intended.fit_lr import ArmData
from intended.lam import logits

from oko_readout.sets import draw_sets, set_means, to_example_head

COUNTS = np.array([200, 20, 2])


def _arm() -> ArmData:
    y = np.repeat(np.arange(3), COUNTS)
    x = np.eye(3, 5)[y] + np.random.default_rng(0).normal(size=(len(y), 5))
    return ArmData("r100", x, y, COUNTS)


@pytest.mark.parametrize("k", [1, 2])
def test_sets_follow_algorithm_one_under_a_hundredfold_imbalance(k: int) -> None:
    arm = _arm()
    pair, rows = draw_sets(arm, k, 20, (0, 0))
    labels = arm.y[rows]
    assert rows.shape == (20 * len(arm.y), k + 2)
    assert (rows[:, 0] != rows[:, 1]).all()
    assert (labels[:, :2] == pair[:, None]).all()
    assert {len(set(row)) for row in labels[:, 1:].tolist()} == {k + 1}
    np.testing.assert_allclose(np.bincount(pair) / len(pair), 1 / 3, atol=0.03)


def test_sets_are_deterministic_and_differ_between_draws() -> None:
    shards = ((0, 1), (0, 1), (0, 2))
    first, again, other = (draw_sets(_arm(), 1, 1, shard)[1] for shard in shards)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_more_odd_classes_than_available_are_refused() -> None:
    with pytest.raises(ValueError):
        draw_sets(_arm(), 3, 1, (0, 0))


@pytest.mark.parametrize("k", [1, 2])
def test_example_head_minimizes_the_explicit_set_loss(k: int) -> None:
    arm, lam = _arm(), 0.01
    pair, rows = draw_sets(arm, k, 2, (0, 0))
    means = set_means(arm.x, rows)
    fit = fit_multinomial_logistic(means, pair, lam)
    head = to_example_head(fit, k)
    summed = logits(head, arm.x)[rows].sum(axis=1)
    np.testing.assert_allclose(summed, logits(fit, means), atol=1e-9)

    main, odd = (torch.nn.Linear(5, 3, dtype=torch.float64) for _ in range(2))
    main.load_state_dict(
        {"weight": torch.tensor(head.coef), "bias": torch.tensor(head.intercept)}
    )
    members = torch.tensor(arm.x[rows]).reshape(-1, 5)
    pair_labels, odd_labels = torch.tensor(pair), torch.tensor(arm.y[rows[:, 2]])
    model = SimpleNamespace(encode=lambda x: x, main_head=main, odd_head=odd)
    joint = oko_set_loss(model, members, len(pair), k + 2, pair_labels, odd_labels)
    with_odd_head = torch.autograd.grad(joint, list(main.parameters()))

    set_logits = main(members).reshape(len(pair), k + 2, 3).sum(1)
    pair_loss = F.cross_entropy(set_logits, pair_labels)
    alone = torch.autograd.grad(pair_loss, list(main.parameters()))
    for joint_gradient, own_gradient in zip(with_odd_head, alone):
        torch.testing.assert_close(joint_gradient, own_gradient, rtol=0, atol=1e-12)
    penalized = alone[0] + lam * (k + 2) ** 2 * main.weight
    assert penalized.abs().max() < 1e-6
    assert alone[1].abs().max() < 1e-6

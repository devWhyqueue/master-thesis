"""SMOTE against its definition: amounts, geometry, seeds and the balanced-sampling identity."""

from __future__ import annotations

import numpy as np
import pytest
from decodability.linear import fit_multinomial_logistic

from intended.fit_lr import ArmData, balanced_weights

from smote_readout.oversample import Draws, draw_synthetic, oversample

SHARD = (0, 0)


def _arm(counts: tuple[int, ...] = (100, 30, 12)) -> ArmData:
    y = np.repeat(np.arange(len(counts)), counts)
    x = np.eye(3, 5)[y] + np.random.default_rng(0).normal(size=(len(y), 5))
    return ArmData("r100", x, y, np.array(counts))


def test_every_class_reaches_the_head_count_behind_unchanged_real_rows() -> None:
    arm = _arm()
    x, y = oversample(arm, draw_synthetic(arm, 5, SHARD))
    np.testing.assert_array_equal(np.bincount(y), [100, 100, 100])
    np.testing.assert_array_equal(x[: len(arm.y)], arm.x)
    np.testing.assert_array_equal(y[: len(arm.y)], arm.y)
    assert 0 not in y[len(arm.y) :]


def test_samples_of_a_class_are_used_equally_often_up_to_one() -> None:
    arm = _arm()
    used = np.bincount(draw_synthetic(arm, 5, SHARD).base, minlength=len(arm.y))
    assert not used[arm.y == 0].any()
    assert set(used[arm.y == 1]) == {2, 3}
    assert set(used[arm.y == 2]) == {7, 8}


def test_less_than_one_synthetic_row_per_sample_uses_a_random_subset_once() -> None:
    arm = _arm((100, 80, 60))
    used = np.bincount(draw_synthetic(arm, 5, SHARD).base, minlength=len(arm.y))
    assert used.max() == 1
    assert used[arm.y == 1].sum() == 20
    assert not used[arm.y == 1][:20].all()


@pytest.mark.parametrize("k", [1, 3, 10])
def test_partners_are_true_nearest_neighbours_of_the_same_class(k: int) -> None:
    arm = _arm()
    draws = draw_synthetic(arm, k, SHARD)
    assert (arm.y[draws.base] == arm.y[draws.partner]).all()
    seen: dict[int, set[int]] = {}
    for base, partner in zip(draws.base.tolist(), draws.partner.tolist()):
        same = np.flatnonzero(arm.y == arm.y[base])
        others = same[same != base]
        distance = np.linalg.norm(arm.x[others] - arm.x[base], axis=1)
        assert partner in others[np.argsort(distance)[:k]]
        seen.setdefault(base, set()).add(partner)
    assert (max(map(len, seen.values())) > 1) == (k > 1)


def test_synthetic_rows_lie_on_the_segment_with_one_gap_for_all_attributes() -> None:
    arm = _arm()
    draws = draw_synthetic(arm, 5, SHARD)
    synthetic = oversample(arm, draws)[0][len(arm.y) :]
    start, step = arm.x[draws.base], arm.x[draws.partner] - arm.x[draws.base]
    gaps = (synthetic - start) / step
    np.testing.assert_allclose(gaps, np.tile(draws.gap[:, None], 5), atol=1e-8)
    assert 0 <= draws.gap.min() < 0.1
    assert 0.9 < draws.gap.max() < 1


def test_duplicate_rows_never_pick_themselves() -> None:
    arm = _arm()
    arm.x[arm.y == 2] = arm.x[-1]
    draws = draw_synthetic(arm, 3, SHARD)
    assert (draws.base != draws.partner).all()


def test_replication_equals_fully_balanced_sampling() -> None:
    arm = _arm((120, 40, 12))
    draws = draw_synthetic(arm, 5, SHARD)
    replicated = oversample(arm, Draws(draws.base, draws.partner, 0 * draws.gap))
    weights = balanced_weights(arm.y, arm.counts, 1.0)
    found = fit_multinomial_logistic(*replicated, 0.01)
    expected = fit_multinomial_logistic(arm.x, arm.y, 0.01, sample_weight=weights)
    np.testing.assert_allclose(found.coef, expected.coef, atol=1e-5)
    np.testing.assert_allclose(found.intercept, expected.intercept, atol=1e-5)


def test_balanced_input_is_returned_unchanged() -> None:
    arm = _arm((20, 20, 20))
    x, y = oversample(arm, draw_synthetic(arm, 5, SHARD))
    np.testing.assert_array_equal(x, arm.x)
    np.testing.assert_array_equal(y, arm.y)


def test_too_many_neighbours_for_a_class_are_refused() -> None:
    draw_synthetic(_arm(), 11, SHARD)
    with pytest.raises(ValueError, match="12"):
        draw_synthetic(_arm(), 12, SHARD)


def test_same_seed_repeats_and_another_draw_or_k_differs() -> None:
    arm = _arm()
    first, again = (draw_synthetic(arm, 5, (0, 1)) for _ in range(2))
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)
    for other in (draw_synthetic(arm, 5, (0, 2)), draw_synthetic(arm, 3, (0, 1))):
        assert not np.array_equal(first.gap, other.gap)

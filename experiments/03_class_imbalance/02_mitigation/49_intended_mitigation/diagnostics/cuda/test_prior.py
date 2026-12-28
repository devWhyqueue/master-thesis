import numpy as np
import pytest

from prior import _counts, _label_order, prior_corrected


def test_correction_moves_ties_to_the_rare_class_only() -> None:
    """Only the near-tie flips, and equal counts change nothing."""
    logits = np.array([[1.0, 0.9], [9.0, 0.0]])
    assert prior_corrected(logits, np.array([99.0, 1.0])).tolist() == [1, 0]
    assert prior_corrected(logits, np.array([5.0, 5.0])).tolist() == [0, 0]
    assert prior_corrected(logits, np.array([99.0, 1.0]), 0.01).tolist() == [0, 0]


def test_counts_must_follow_the_assigned_order() -> None:
    """Counts that contradict the draw's frequency order are rejected."""
    by_name = {"b": 1, "a": 10}
    assert _counts(["a", "b"], by_name, np.array([0, 1])).tolist() == [10, 1]
    with pytest.raises(ValueError):
        _counts(["a", "b"], by_name, np.array([1, 0]))


def test_label_order_inverts_the_canonical_permutation() -> None:
    """Gathering the split's own order with the permutation gives the canonical order."""
    canonical = np.array([2, 0, 1])
    local = _label_order(["a", "b", "c"], canonical)
    assert local == ["b", "c", "a"]
    assert [local[i] for i in canonical] == ["a", "b", "c"]

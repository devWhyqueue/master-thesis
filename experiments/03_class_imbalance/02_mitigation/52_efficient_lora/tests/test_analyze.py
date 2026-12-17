"""Confirmation contrasts, materiality, and the reference-reproduction guard."""

from __future__ import annotations

import numpy as np
import pytest

from efficient_lora import REFERENCE_POINTS
from efficient_lora.report.confirm import _blocks, _check_reference


def _dist(point: float, spread: float = 0.2) -> np.ndarray:
    return np.concatenate([[point], point + spread * np.random.default_rng(int(point * 100)).normal(size=2000)])


def test_blocks_define_recovery_gain_and_paired_rules() -> None:
    dists = {
        "ce:r1": _dist(42.0), "ce:r100": _dist(33.0), "bs:r100": _dist(38.7),
        "ref:r1": _dist(40.4), "ref:r100": _dist(36.0), "lora:r1": _dist(41.0), "lora:r100": _dist(37.5),
    }
    blocks = _blocks(dists)
    lora = blocks["methods"]["lora"]
    assert lora["R"]["point"] == pytest.approx(4.5) and lora["G"]["point"] == pytest.approx(-1.0)
    assert lora["R_minus_G"]["point"] == pytest.approx(5.5)
    assert lora["share"]["point"] == pytest.approx(0.5)
    assert blocks["paired"]["lora_minus_ref:r100"]["verdict"] == "material"
    assert blocks["paired"]["lora_minus_bs:r100"]["verdict"] == "not_material"
    assert blocks["paired"]["lora_minus_bs:r1"]["point"] == pytest.approx(-1.0)


def test_reference_must_reproduce_issue12() -> None:
    dists = {label: np.array([value, value]) for label, value in REFERENCE_POINTS.items()}
    assert _check_reference(dists) == REFERENCE_POINTS
    dists["ref:r1"] = dists["ref:r1"] - 1e-5  # near-tie refit noise passes
    _check_reference(dists)
    dists["ref:r100"] = np.array([36.08, 36.08])
    with pytest.raises(ValueError, match="reproduce"):
        _check_reference(dists)

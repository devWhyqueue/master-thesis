"""Contrast arithmetic, run-audit aggregation and the report fragments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lora_crt.analyze import audits, contrasts
from lora_crt.report import render


def _dists() -> dict[str, np.ndarray]:
    values = {"ce:r1": 74.0, "ce:r100": 71.0, "bs:r100": 73.2, "lora:r1": 74.5, "lora:r100": 74.0}
    return {k: np.full(11, v) for k, v in values.items()}


def test_contrasts_split_total_and_imbalance_specific_gain() -> None:
    out = contrasts(_dists())
    assert out["D"]["point"] == pytest.approx(3.0)
    assert out["lora"]["R"]["point"] == pytest.approx(3.0)
    assert out["lora"]["share"]["point"] == pytest.approx(1.0)
    assert out["lora"]["G"]["point"] == pytest.approx(0.5)
    assert out["lora"]["R_minus_G"]["point"] == pytest.approx(2.5)
    assert out["bs"]["share"]["point"] == pytest.approx(2.2 / 3.0)
    assert out["lora_minus_bs"]["point"] == pytest.approx(0.8)
    assert out["lora_minus_bs"]["verdict"] == "not_material"
    assert out["specific_minus_bs"]["point"] == pytest.approx(0.3)


def _audit(cosine: float, active: int, digest: str = "a") -> dict:
    return {
        "zero_update": {"min_cosine": cosine, "max_rel_l2": 0.002},
        "frozen_sha256": digest,
        "gradient": {"active_last": active, "lora_tensors": 128},
        "loss_finite": True,
    }


def test_audits_report_worst_run_and_digests() -> None:
    out = audits([_audit(0.99999, 128), _audit(0.9995, 120, "b")])
    assert out["runs"] == 2 and out["min_cosine"] == 0.9995
    assert out["frozen_digests"] == ["a", "b"]
    assert not out["all_lora_tensors_active"]


def test_render_writes_fragments_and_figure(tmp_path: Path) -> None:
    analysis = contrasts(_dists())
    block = {"point": 0.7, "lower": 0.6, "upper": 0.9}
    analysis["exp49_crt"] = {"R": block, "share": block, "G": block, "R_minus_G": block}
    analysis["ba"] = {k: {"point": 70.0, "lower": 69.0, "upper": 71.0} for k in _dists()}
    arm = {"train_ba": 97.0, "val_ba": 74.6, "head_val_ba": 58.4, "val_cosine": 0.74}
    analysis["diagnostics"] = {"r1": arm, "r100": arm}
    render(analysis, tmp_path)
    assert "LoRA cRT $-$ BS & 0.80" in (tmp_path / "tab_contrasts.tex").read_text()
    assert "$\\rho=100$ & 97.00" in (tmp_path / "tab_diagnostics.tex").read_text()
    assert (tmp_path / "tab_ba.tex").is_file() and (tmp_path / "recovery_share.pdf").is_file()

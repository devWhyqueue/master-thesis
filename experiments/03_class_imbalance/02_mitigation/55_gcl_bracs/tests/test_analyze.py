"""Reproduction gate, contrast arithmetic, record alignment and table fragments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from imbalance_benchmark.common import write_run_record

from analyze.paths import shard_keys

from gcl_bracs.analyze import alignment, audits, contrasts
from gcl_bracs.records import check_reproduction, write_records
from gcl_bracs.report import render


def test_reproduction_gate_uses_mean_and_individual_limits() -> None:
    assert check_reproduction([41.0, 40.6], [41.0, 40.2])["passed"]
    assert not check_reproduction([41.0, 40.0], [41.0, 40.6])["passed"]
    assert not check_reproduction([41.3, 40.5], [41.0, 40.2])["passed"]


def test_records_refuse_without_a_passed_reproduction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reproduction missing"):
        write_records({}, tmp_path)


def _dists() -> dict[str, np.ndarray]:
    values = {
        "ce:r1": 42.0,
        "ce:r100": 33.0,
        "bs:r100": 38.0,
        "gcl2:r1": 39.5,
        "gcl2:r100": 36.5,
        "gcl:r1": 41.5,
        "gcl:r100": 38.5,
    }
    return {k: np.full(11, v) for k, v in values.items()}


def test_contrasts_separate_total_and_imbalance_specific_differences() -> None:
    out = contrasts(_dists())
    assert out["D"]["point"] == pytest.approx(9.0)
    assert out["gcl"]["R"]["point"] == pytest.approx(5.5)
    assert out["gcl"]["G"]["point"] == pytest.approx(-0.5)
    assert out["gcl"]["R_minus_G"]["point"] == pytest.approx(6.0)
    assert out["gcl2"]["R_minus_G"]["point"] == pytest.approx(6.0)
    paired = out["paired"]
    assert paired["gcl_minus_gcl2:r100"]["point"] == pytest.approx(2.0)
    assert paired["gcl_minus_gcl2:specific"]["point"] == pytest.approx(0.0)
    assert paired["gcl_minus_bs:r100"]["point"] == pytest.approx(0.5)
    assert paired["gcl_minus_bs:specific"]["point"] == pytest.approx(1.0)
    assert paired["gcl2_minus_bs:r100"]["point"] == pytest.approx(-1.5)


def _record(path: Path, counts: dict[str, int], preds: list[int]) -> Path:
    labels = np.array([0, 1, 2, 1])
    record = {
        "class_counts": counts,
        "splits": {"test": {"labels": labels, "preds": np.asarray(preds)}},
    }
    write_run_record(path, record)
    return path


def test_alignment_requires_rows_classes_and_complete_predictions(tmp_path: Path) -> None:
    counts = {"a": 100, "b": 10, "c": 1}
    good = _record(tmp_path / "good", counts, [0, 1, 1, 2])
    dirs = {label: {k: good for k in shard_keys()} for label in ("ce:r100", "gcl:r100")}
    assert alignment(dirs) == {"shards": 30, "labels": 2}
    bad = {
        "allocation": _record(tmp_path / "allocation", {"a": 10, "b": 100, "c": 1}, [0, 1, 1, 2]),
        "range": _record(tmp_path / "range", counts, [0, 1, 1, 3]),
    }
    for path in bad.values():
        dirs["gcl:r100"] = {**dirs["gcl:r100"], (2, 9): path}
        with pytest.raises(ValueError, match="shard"):
            alignment(dirs)


def test_audits_collect_multipliers_per_arm() -> None:
    def row(arm: str, stage1: float, active: int) -> dict:
        return {
            "run": {"arm": arm},
            "frozen_sha256": "x",
            "gradient": {"active_last": active, "lora_tensors": 4},
            "loss_finite": True,
            "updates": 25,
            "multiplier": {"stage1": stage1, "stage2": stage1 / 5},
            "stage1_seconds": 1800.0,
        }

    out = audits([row("r1", 0.0, 4), row("r100", 0.6934, 3)])
    assert out["multiplier"]["r1"]["stage1"] == [0.0]
    assert out["multiplier"]["r100"]["stage2"] == [pytest.approx(0.13868)]
    assert not out["all_lora_tensors_active"] and out["gpu_hours"] == 1.0


def test_render_writes_every_fragment(tmp_path: Path) -> None:
    analysis = contrasts(_dists())
    analysis["ba"] = {k: {"point": 40.0, "lower": 39.0, "upper": 41.0} for k in _dists()}
    third = {"head": 50.0, "body": 40.0, "tail": 30.0}
    analysis["thirds"] = {f"{m}:r100": third for m in ("ce", "bs", "gcl", "gcl2")}
    analysis["reproduction"] = {
        "allocations": [[0, 1]],
        "reference": [41.71],
        "found": [41.65],
        "differences": [-0.06],
        "reference_mean": 41.71,
        "found_mean": 41.65,
        "mean_difference": -0.06,
    }
    render(analysis, tmp_path)
    assert "Revised GCL $-$ BS" in (tmp_path / "tab_paired.tex").read_text()
    assert "0 & 1 & 41.71 & 41.65 & -0.06" in (tmp_path / "tab_reproduction.tex").read_text()
    assert {p.name for p in tmp_path.glob("tab_*.tex")} == {
        f"tab_{n}.tex" for n in ("ba", "recovery", "paired", "thirds", "reproduction")
    }

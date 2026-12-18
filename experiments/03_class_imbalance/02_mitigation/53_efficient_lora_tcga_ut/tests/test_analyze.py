"""Confirmation record mapping (step-0 splits read frozen BS) and report rendering in both outcomes."""

from __future__ import annotations

from pathlib import Path

import pytest

import lora_tcga.analyze as analyze
import lora_tcga.report as report

CI = {"point": 1.0, "lower": 0.5, "upper": 1.5, "verdict": "not_material"}


def test_step0_split_reads_frozen_bs_records(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyze, "load_lock", lambda _: {0: ("A", 600), 1: ("A", 0), 2: ("A", 0)})
    monkeypatch.setattr(analyze, "record_dir", lambda c, s, a, m, d: Path("lora") / f"{s}_{d}")
    monkeypatch.setattr(analyze, "frozen_dir", lambda c, s, a, m, p, d: Path(f"{m}_{a}") / f"{s}_{d}")
    dirs = analyze._dirs({})
    assert dirs["lora:r100"][(0, 3)] == Path("lora/0_3")
    assert dirs["lora:r100"][(1, 3)] == dirs["bs:r100"][(1, 3)] == Path("bs_r100/1_3")
    assert dirs["ce:r1"][(2, 9)] == Path("ce_r1/2_9") and len(dirs["ce:r100"]) == 30


def _screen(passed: bool) -> dict:
    point = {"train_ba": 80.0, "val_ba": 73.0, "head_val_ba": 70.0,
             "drift": {"val": {"mean_cosine": 0.95, "mean_rel_l2": 0.3}}}
    run = {"split": 0, "draw": 0, "stop": 1200, "train_seconds": 3000.0, "extract_seconds": 1500.0,
           "seconds": 5000.0, "peak_gpu_mb": 20000.0}
    return {
        "curves": {str(s): {str(t): point for t in (150, 600, 1200)} for s in range(3)},
        "selection": {
            "selected": {str(s): {"recipe": "A", "step": 0} for s in range(3)},
            "scores": {str(s): {"0": 73.0, "150": 73.1, "600": 72.5, "1200": 72.0} for s in range(3)},
            "decision": {"split_gain": {str(s): 0.0 for s in range(3)}, "mean_gain": 0.0,
                         "positive_splits": 0, "passed": passed},
        },
        "cost": {"runs": [run], "training_runs": 1, "restores": 0, "gpu_seconds": 5000.0, "devices": ["A100"]},
    }


@pytest.mark.parametrize("confirmed", [False, True])
def test_render_writes_tables_and_figure(tmp_path: Path, confirmed: bool) -> None:
    confirmation = None
    if confirmed:
        confirmation = {
            "ba": {k: CI for k in ("ce:r100", "bs:r100", "lora:r100")},
            "D": CI,
            "methods": {m: {"R": CI, "share": CI} for m in ("lora", "bs")},
            "lora_minus_bs": CI,
        }
    report.render({"screening": _screen(confirmed), "confirmation": confirmation}, tmp_path)
    screening = (tmp_path / "tab_screening.tex").read_text(encoding="utf-8")
    assert "0 & 73.00 & 73.10 & 72.50 & 72.00 & Step 0 & +0.00" in screening
    assert (tmp_path / "tab_confirmation.tex").is_file() == confirmed
    assert (tmp_path / "validation_gain.pdf").stat().st_size > 0

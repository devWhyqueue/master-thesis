"""Reference reproduction, matched rows, checkpoint sweep, and test-only-after-lock on exp-49's world."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from imbalance_benchmark.common import RUN_RECORD_NAME

from intended import lora_dirs
from intended.lam import logits
from intended_world import build_world, patch_freeze_loader
from mitigation.train import Stage1Artifacts, save_stage1

from efficient_lora import AUDIT_NAME, checkpoint_file, record_dir, run_root, study_file
from efficient_lora.readout.mlr import cache_arm, check_rows, fit_readout, load_split
from efficient_lora.readout.reference import REPRODUCTION_NAME, fit_reference
from efficient_lora.readout.sweep import sweep_split
from efficient_lora.selection import SELECTION_NAME, summary_path


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """exp-49's synthetic world as this study's config."""
    patch_freeze_loader(monkeypatch)
    config = build_world(tmp_path)
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": str(tmp_path / "study")}
    config["study"] = {"issue12_dir": str(tmp_path / "issue12")}
    return config


def _f16(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x)).to(torch.float16)


def _stage1(config: dict, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """An exp-41-shaped ``stage1.pt`` whose embeddings are the cache features; returns (val, test)."""
    train_df, names, evals = load_split(config, 0)
    cache = cache_arm(config, (train_df, names), (0, 0, arm))
    out = lora_dirs(config)[0]["results"] / f"{arm}_ce" / "draw_0"
    out.mkdir(parents=True)
    art = Stage1Artifacts(_f16(cache.x), cache.y, _f16(evals.val_x), evals.val_y, _f16(evals.test_x), evals.test_y,
                          cache.counts, {}, False, None, None)
    save_stage1(out / "stage1.pt", art)
    return evals.val_x, evals.test_x


def _issue12(config: dict, arm: str, shift_lambda: bool = False) -> None:
    train_df, names, evals = load_split(config, 0)
    cache = cache_arm(config, (train_df, names), (0, 0, arm))
    as16 = lambda x: np.asarray(_f16(x).double())  # noqa: E731
    readout = fit_readout(as16(cache.x), as16(evals.val_x), cache, evals)
    lam = readout.selection["selected_lambda"] * (10.0 if shift_lambda else 1.0)
    path = Path(config["study"]["issue12_dir"])
    path.mkdir(exist_ok=True)
    np.savez(path / f"{arm}_0_0.npz", adapt_lr=logits(readout.best, as16(evals.test_x)).argmax(1), lam=lam)


def test_reference_reproduces_issue12_and_detects_mismatch(world: dict) -> None:
    for arm in ("r1", "r100"):
        _stage1(world, arm)
    _issue12(world, "r1")
    _issue12(world, "r100", shift_lambda=True)
    fit_reference(world, 0, [0])
    results = {arm: json.loads((record_dir(world, 0, arm, "ref", 0) / REPRODUCTION_NAME).read_text()) for arm in ("r1", "r100")}
    assert results["r1"]["passed"] and results["r1"]["agreement"] == 1.0
    assert not results["r100"]["passed"]
    assert (record_dir(world, 0, "r100", "ref", 0) / RUN_RECORD_NAME).is_file()


def test_rows_must_match_cache(world: dict) -> None:
    train_df, names, evals = load_split(world, 0)
    cache = cache_arm(world, (train_df, names), (0, 0, "r100"))
    with pytest.raises(ValueError, match="training rows"):
        check_rows(cache, {"train_y": cache.y[::-1], "counts": cache.counts}, evals)
    with pytest.raises(ValueError, match="val_y"):
        check_rows(cache, {"train_y": cache.y, "counts": cache.counts, "val_y": evals.val_y[::-1]}, evals)


def _run(world: dict, recipe: str, steps: tuple[int, ...]) -> Path:
    train_df, names, evals = load_split(world, 0)
    cache = cache_arm(world, (train_df, names), (0, 0, "r100"))
    root = run_root(world, 0, "r100", recipe, 0)
    root.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for step in steps:
        val = evals.val_x + 0.01 * step * rng.normal(size=evals.val_x.shape)
        torch.save({"train_embeddings": _f16(cache.x), "train_y": cache.y, "counts": cache.counts,
                    "val_embeddings": _f16(val), "val_y": evals.val_y,
                    "head_val_logits": np.zeros((len(val), len(names)))}, checkpoint_file(root, "ckpt", step))
    (root / AUDIT_NAME).write_text("{}")
    return root


def test_sweep_fits_validation_only_until_lock(world: dict) -> None:
    root = _run(world, "B", (25, 75, 150))
    assert sweep_split(world, 0) == 3
    summary = json.loads(summary_path(root, 75).read_text())
    assert {"val_scores", "train_ba", "head_val_ba", "drift"} <= set(summary)
    assert summary["drift"]["train"]["mean_cosine"] > 0.999
    assert sweep_split(world, 0) == 0
    assert not record_dir(world, 0, "r100", "lora", 0).exists()
    study_file(world, SELECTION_NAME).write_text(json.dumps({"selected": {"0": {"recipe": "B", "step": 75}}}))
    _, _, evals = load_split(world, 0)
    torch.save({"step": 75, "test_embeddings": _f16(evals.test_x), "test_y": evals.test_y}, checkpoint_file(root, "test", 75))
    sweep_split(world, 0)
    stored = json.loads((record_dir(world, 0, "r100", "lora", 0) / "lambda.json").read_text())
    assert (stored["recipe"], stored["step"]) == ("B", 75)

"""CPU stage: issue #12's matched balanced MLR of the original exp-41 LoRA CE embeddings.

``fit_reference`` refits the readout from ``stage1.pt`` on the cache-matched rows and compares
its selected lambda and test BA with the stored issue #12 predictions; ``check_reference`` must
pass for all 60 (split, draw, ratio) records before any result is interpreted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)
from imbalance_benchmark.common import REPO_ROOT, write_json

from centre import N_DRAWS

from mitigation.train import STAGE1_ARTIFACT_NAME, load_stage1

from intended import lora_dirs
from intended.lam import logits

from efficient_lora import (
    ARMS,
    REPORT_DIR,
    record_dir,
)
from efficient_lora.readout.mlr import (
    Readout,
    as_numpy,
    cache_arm,
    check_rows,
    drift,
    fit_readout,
    load_split,
    record_done,
    write_record,
)

__all__ = ["REPRODUCTION_NAME", "check_reference", "fit_reference"]

REPRODUCTION_NAME = "reproduction.json"
BA_TOLERANCE_PP = 0.01


def _issue12(
    config: dict[str, Any], split: int, draw: int, arm: str
) -> tuple[float, np.ndarray]:
    path = Path(config["study"]["issue12_dir"])
    path = path if path.is_absolute() else REPO_ROOT / path
    with np.load(path / f"{arm}_{split}_{draw}.npz") as stored:
        return float(stored["lam"]), np.asarray(stored["adapt_lr"])


def _reproduction(
    config: dict[str, Any],
    where: tuple[int, int, str],
    readout: Readout,
    test: tuple[Any, np.ndarray],
) -> dict[str, Any]:
    split, draw, arm = where
    evals, test_x = test
    cases = evals.test_id["case_id"].astype(str).to_numpy()
    preds = logits(readout.best, test_x).argmax(axis=1)
    lam, stored = _issue12(config, split, draw, arm)
    ba, stored_ba = (
        100.0 * _macro_recall_mean(evals.test_y, p, cases) for p in (preds, stored)
    )
    return {
        "lambda": readout.selection["selected_lambda"],
        "issue12_lambda": lam,
        "agreement": float(np.mean(preds == stored)),
        "ba": ba,
        "issue12_ba": stored_ba,
        "passed": bool(
            np.isclose(lam, readout.selection["selected_lambda"])
            and abs(ba - stored_ba) < BA_TOLERANCE_PP
        ),
    }


def _reference_arm(
    config: dict[str, Any], where: tuple[int, int, str], data: Any
) -> None:
    split, draw, arm = where
    train_df, names, evals = data
    source = (
        lora_dirs(config)[split]["results"]
        / f"{arm}_ce"
        / f"draw_{draw}"
        / STAGE1_ARTIFACT_NAME
    )
    art = load_stage1(source)
    cache = cache_arm(config, (train_df, names), where)
    stored = {
        "train_y": art.train_y,
        "counts": art.counts,
        "val_y": art.val_y,
        "test_y": art.test_y,
    }
    check_rows(cache, stored, evals)
    x, v, t = (
        as_numpy(e)
        for e in (art.train_embeddings, art.val_embeddings, art.test_embeddings)
    )
    readout = fit_readout(x, v, cache, evals)
    out_dir = record_dir(config, split, arm, "ref", draw)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        out_dir / REPRODUCTION_NAME, _reproduction(config, where, readout, (evals, t))
    )
    extra = {
        "source": str(source),
        "drift": {"train": drift(x, cache.x), "val": drift(v, evals.val_x)},
    }
    write_record(
        config,
        (split, draw, arm, "ref"),
        readout,
        (v, t),
        (evals, names, cache.counts, extra),
    )


def fit_reference(config: dict[str, Any], split: int, draws: list[int]) -> None:
    """Refit the original-LoRA matched readout of every missing (draw, arm) of one split."""
    data = load_split(config, split)
    for draw in draws:
        for arm in ARMS:
            if not record_done(config, split, draw, arm, "ref"):
                _reference_arm(config, (split, draw, arm), data)


def check_reference(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """All 60 reference refits must reproduce issue #12 (same lambda, BA within 0.01 pp)."""
    rows = {}
    for split in (0, 1, 2):
        for draw in range(N_DRAWS):
            for arm in ARMS:
                path = record_dir(config, split, arm, "ref", draw) / REPRODUCTION_NAME
                rows[f"{split}_{draw}_{arm}"] = (
                    json.loads(path.read_text(encoding="utf-8"))
                    if path.is_file()
                    else None
                )
    found = [r for r in rows.values() if r is not None]
    payload = {
        "missing": [k for k, r in rows.items() if r is None],
        "failed": [k for k, r in rows.items() if r is not None and not r["passed"]],
        "max_ba_diff_pp": max(
            (abs(r["ba"] - r["issue12_ba"]) for r in found), default=None
        ),
        "min_agreement": min((r["agreement"] for r in found), default=None),
    }
    payload["passed"] = not payload["missing"] and not payload["failed"]
    path = report_dir / "reference_check.json"
    write_json(path, payload)
    return path

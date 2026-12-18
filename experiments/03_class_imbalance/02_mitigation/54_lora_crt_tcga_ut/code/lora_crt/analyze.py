"""Paired bootstrap of LoRA cRT against exp-49's frozen CE and BS at rho 1 and rho 100, plus run checks.

Reuses exp-52's paired design (exp-45 ``_Design``, 10,000 replicates, exp-49's material rule:
point >= 1 pp and lower bound > 0). Frozen BS must reproduce exp-49's TCGA-UT D and R before any
contrast is reported. BS equals CE at rho 1 (uniform class weights), so its G is zero by construction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import output_root, write_json

from analyze.paths import shard_keys

from intended.analyze import _interval, share_summary, summarize

from efficient_lora import frozen_dir, record_dir, run_root
from efficient_lora.readout.reference import BA_TOLERANCE_PP
from efficient_lora.report.confirm import _distributions, _require_paired
from efficient_lora.report.pilot import costs
from efficient_lora.selection import selected_val_ba, summary_path

from lora_tcga.analyze import exp49_bs
from lora_tcga.screen import read_json

from lora_crt import (
    ARMS,
    EXP49_ANALYSIS,
    EXP53_ANALYSIS,
    RECIPE,
    REPORT_DIR,
    SPLITS,
    STEP,
)
from lora_crt.report import render

__all__ = ["audits", "contrasts", "diagnostics", "run_analyze"]


def _dirs(config: dict[str, Any]) -> dict[str, dict[tuple[int, int], Path]]:
    keys = shard_keys()
    dirs = {
        f"lora:{a}": {(s, d): record_dir(config, s, a, "lora", d) for s, d in keys}
        for a in ARMS
    }
    for a in ARMS:
        dirs[f"ce:{a}"] = {
            (s, d): frozen_dir(config, s, a, "ce", None, d) for s, d in keys
        }
    dirs["bs:r100"] = {
        (s, d): frozen_dir(config, s, "r100", "bs", 1.0, d) for s, d in keys
    }
    return dirs


def contrasts(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    """D, R, share, G and R - G of LoRA cRT; R and share of BS; LoRA minus BS, total and imbalance-specific."""
    d = dists["ce:r1"] - dists["ce:r100"]
    r = dists["lora:r100"] - dists["ce:r100"]
    g = dists["lora:r1"] - dists["ce:r1"]
    r_bs = dists["bs:r100"] - dists["ce:r100"]
    return {
        "D": summarize(d),
        "lora": {
            "R": summarize(r),
            "share": share_summary(r / d),
            "G": summarize(g),
            "R_minus_G": summarize(r - g),
            "specific_share": share_summary((r - g) / d),
        },
        "bs": {"R": summarize(r_bs), "share": share_summary(r_bs / d)},
        "lora_minus_bs": summarize(r - r_bs),
        "specific_minus_bs": summarize(r - g - r_bs),
    }


def _check_bs(found: dict[str, float]) -> dict[str, float]:
    reference = exp49_bs()
    for key, value in found.items():
        if abs(value - reference[key]["point"]) > BA_TOLERANCE_PP:
            raise ValueError(f"frozen BS {key} = {value} does not reproduce exp-49")
    return found


def _audit_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    paths = sorted((output_root(config) / "lora").glob("split=*/*/draw_*/audit.json"))
    return [read_json(p) for p in paths]


def audits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-update agreement, frozen digest, gradient coverage and finite loss over every run."""
    return {
        "runs": len(rows),
        "min_cosine": min(r["zero_update"]["min_cosine"] for r in rows),
        "max_rel_l2": max(r["zero_update"]["max_rel_l2"] for r in rows),
        "frozen_digests": sorted({r["frozen_sha256"] for r in rows}),
        "all_lora_tensors_active": all(
            r["gradient"]["active_last"] == r["gradient"]["lora_tensors"] for r in rows
        ),
        "loss_finite": all(r["loss_finite"] for r in rows),
    }


_FIELDS = {
    "train_ba": lambda v: v["train_ba"],
    "head_val_ba": lambda v: v["head_val_ba"],
    "val_cosine": lambda v: v["drift"]["val"]["mean_cosine"],
}


def _summary(config: dict[str, Any], split: int, arm: str, draw: int) -> Path:
    return summary_path(run_root(config, split, arm, RECIPE, draw), STEP)


def diagnostics(config: dict[str, Any]) -> dict[str, Any]:
    """Per arm: mean readout train/val BA, CE-head val BA and feature drift; draw 0 against exp-53."""
    out: dict[str, Any] = {}
    for arm in ARMS:
        paths = [_summary(config, s, arm, d) for s, d in shard_keys()]
        rows = [read_json(p) for p in paths]
        out[arm] = {
            "val_ba": float(np.mean([selected_val_ba(p) for p in paths])),
            **{k: float(np.mean([f(v) for v in rows])) for k, f in _FIELDS.items()},
        }
    screened = read_json(EXP53_ANALYSIS)["screening"]["selection"]["scores"]
    out["draw0_minus_exp53"] = {
        str(s): selected_val_ba(_summary(config, s, "r100", 0))
        - screened[str(s)][str(STEP)]
        for s in SPLITS
    }
    return out


def run_analyze(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` (contrasts, BA intervals, checks, diagnostics, cost, exp-49 cRT) and render."""
    dirs = _dirs(config)
    _require_paired(dirs)
    dists, extra = _distributions(config, dirs)
    found = {
        "D": float(dists["ce:r1"][0] - dists["ce:r100"][0]),
        "R": float(dists["bs:r100"][0] - dists["ce:r100"][0]),
    }
    exp49 = read_json(EXP49_ANALYSIS)["datasets"]["tcga_ut"]["methods"]["crt"]
    analysis = {
        "bs_reproduced": _check_bs(found),
        "ba": {label: _interval(v) for label, v in dists.items()},
        **contrasts(dists),
        "replicates": extra["replicates"],
        "audits": audits(_audit_rows(config)),
        "diagnostics": diagnostics(config),
        "cost": costs(config),
        "exp49_crt": {k: exp49[k] for k in ("R", "share", "G", "R_minus_G")},
    }
    write_json(report_dir / "analysis.json", analysis)
    render(analysis, report_dir)
    return report_dir / "analysis.json"

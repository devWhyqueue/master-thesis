"""Paired bootstrap of the revised GCL against exp-49's frozen CE, frozen BS and original GCL (GCL2).

exp-49's records are re-selected with its own validation-only rule (``_specs``, ``_selected_dirs``)
and must reproduce its BRACS D, R_BS, R_GCL2 and G_GCL2 within 0.01 pp before any contrast is
reported. The paired design is exp-45's ``_Design`` (10,000 replicates, shared draw weights), via
exp-52's ``_distributions``; the material rule is exp-49's (point >= 1 pp, lower bound > 0).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.common import read_run_record, write_json

from analyze.paths import shard_keys

from intended.analyze import _interval, _selected_dirs, _specs, share_summary, summarize

from efficient_lora import AUDIT_NAME, record_dir
from efficient_lora.readout.reference import BA_TOLERANCE_PP
from efficient_lora.report.confirm import _distributions

from gcl_bracs import ARMS, EXP49_ANALYSIS, REPORT_DIR, run_root, tasks
from gcl_bracs.records import METHOD, REPRODUCTION_NAME, read_json
from gcl_bracs.report import render

__all__ = ["alignment", "audits", "contrasts", "diagnostics", "run_analyze"]

Dirs = dict[str, dict[tuple[int, int], Path]]
_EXP49_LABELS = ("ce:r1", "ce:r100", "bs:r100", "gcl2:r1", "gcl2:r100")


def _dirs(config: dict[str, Any]) -> Dirs:
    exp49 = {**config, "paths": {"outputs": config["intended_outputs"]}}
    specs = _specs(exp49)
    _, dirs = _selected_dirs({label: specs[label] for label in _EXP49_LABELS})
    for arm in ARMS:
        dirs[f"gcl:{arm}"] = {
            (s, d): record_dir(config, s, arm, METHOD, d) for s, d in shard_keys()
        }
    return dirs


def _test(directory: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    record = read_run_record(
        directory, splits=("test",), array_fields=("labels", "preds")
    )
    if record is None:
        raise ValueError(f"missing run record: {directory}")
    test = record["splits"]["test"]
    return np.asarray(test["labels"]), np.asarray(test["preds"]), record["class_counts"]


def alignment(dirs: Dirs) -> dict[str, int]:
    """Per shard: CE's test labels, the same arm's per-class training counts, complete predictions."""
    for shard in shard_keys():
        labels, _, _ = _test(dirs["ce:r100"][shard])
        for label, by_shard in dirs.items():
            found, preds, counts = _test(by_shard[shard])
            reference = _test(dirs[f"ce:{label.split(':')[1]}"][shard])[2]
            if not np.array_equal(found, labels) or counts != reference:
                raise ValueError(
                    f"shard {shard}: {label} rows or classes differ from CE"
                )
            if (
                len(preds) != len(labels)
                or not np.isin(preds, np.arange(len(counts))).all()
            ):
                raise ValueError(f"shard {shard}: {label} predictions incomplete")
    return {"shards": len(shard_keys()), "labels": len(dirs)}


def _block(dists: dict[str, np.ndarray], method: str) -> dict[str, Any]:
    d = dists["ce:r1"] - dists["ce:r100"]
    r = dists[f"{method}:r100"] - dists["ce:r100"]
    g = dists[f"{method}:r1"] - dists["ce:r1"]
    return {
        "R": summarize(r),
        "share": share_summary(r / d),
        "G": summarize(g),
        "R_minus_G": summarize(r - g),
        "specific_share": share_summary((r - g) / d),
    }


def contrasts(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    """D; R, R/D, G, R - G of GCL and original GCL; BS; and the paired method differences."""
    d = dists["ce:r1"] - dists["ce:r100"]
    r_bs = dists["bs:r100"] - dists["ce:r100"]
    specific = {
        m: dists[f"{m}:r100"] - dists["ce:r100"] - dists[f"{m}:r1"] + dists["ce:r1"]
        for m in ("gcl", "gcl2")
    }
    return {
        "D": summarize(d),
        "gcl": _block(dists, "gcl"),
        "gcl2": _block(dists, "gcl2"),
        "bs": {"R": summarize(r_bs), "share": share_summary(r_bs / d)},
        "paired": {
            "gcl_minus_gcl2:r100": summarize(dists["gcl:r100"] - dists["gcl2:r100"]),
            "gcl_minus_gcl2:r1": summarize(dists["gcl:r1"] - dists["gcl2:r1"]),
            "gcl_minus_gcl2:specific": summarize(specific["gcl"] - specific["gcl2"]),
            "gcl_minus_bs:r100": summarize(dists["gcl:r100"] - dists["bs:r100"]),
            "gcl_minus_bs:specific": summarize(specific["gcl"] - r_bs),
            "gcl2_minus_bs:r100": summarize(dists["gcl2:r100"] - dists["bs:r100"]),
        },
    }


def _check_exp49(dists: dict[str, np.ndarray]) -> dict[str, float]:
    exp49 = read_json(EXP49_ANALYSIS)["datasets"]["bracs"]
    expected = {
        "D": exp49["baseline"]["D"]["point"],
        "R_bs": exp49["methods"]["bs"]["R"]["point"],
        "R_gcl2": exp49["methods"]["gcl2"]["R"]["point"],
        "G_gcl2": exp49["methods"]["gcl2"]["G"]["point"],
    }
    found = {
        "D": dists["ce:r1"][0] - dists["ce:r100"][0],
        "R_bs": dists["bs:r100"][0] - dists["ce:r100"][0],
        "R_gcl2": dists["gcl2:r100"][0] - dists["ce:r100"][0],
        "G_gcl2": dists["gcl2:r1"][0] - dists["ce:r1"][0],
    }
    for key, value in found.items():
        if abs(value - expected[key]) > BA_TOLERANCE_PP:
            raise ValueError(
                f"{key} = {value} does not reproduce exp-49's {expected[key]}"
            )
    return {key: float(value) for key, value in found.items()}


def audits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run count, frozen digests, gradient coverage, finite losses, update count and multipliers."""
    return {
        "runs": len(rows),
        "frozen_digests": sorted({r["frozen_sha256"] for r in rows}),
        "all_lora_tensors_active": all(
            r["gradient"]["active_last"] == r["gradient"]["lora_tensors"] for r in rows
        ),
        "loss_finite": all(r["loss_finite"] for r in rows),
        "updates": sorted({r["updates"] for r in rows}),
        "multiplier": {
            arm: {
                stage: sorted(
                    {
                        round(r["multiplier"][stage], 6)
                        for r in rows
                        if r["run"]["arm"] == arm
                    }
                )
                for stage in ("stage1", "stage2")
            }
            for arm in ARMS
        },
        "gpu_hours": sum(r["stage1_seconds"] for r in rows) / 3600,
    }


def diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per arm: mean classifier train BA, validation BA and validation cosine to the frozen cache."""
    return {
        arm: {
            key: float(np.mean([r[key] for r in rows if r["run"]["arm"] == arm]))
            for key in ("train_ba", "val_ba", "val_cosine")
        }
        for arm in ARMS
    }


def run_analyze(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` (checks, BA, contrasts, thirds, audits, diagnostics) and the tables."""
    dirs = _dirs(config)
    aligned = alignment(dirs)
    dists, extra = _distributions(config, dirs)
    rows = [read_json(run_root(config, run) / AUDIT_NAME) for run in tasks()]
    analysis = {
        "reproduction": read_json(report_dir / REPRODUCTION_NAME),
        "exp49_reproduced": _check_exp49(dists),
        "alignment": aligned,
        "ba": {label: _interval(v) for label, v in dists.items()},
        **contrasts(dists),
        "thirds": {k: v for k, v in extra["thirds"].items() if k.endswith(":r100")},
        "replicates": extra["replicates"],
        "audits": audits(rows),
        "diagnostics": diagnostics(rows),
    }
    write_json(report_dir / "analysis.json", analysis)
    render(analysis, report_dir)
    return report_dir / "analysis.json"

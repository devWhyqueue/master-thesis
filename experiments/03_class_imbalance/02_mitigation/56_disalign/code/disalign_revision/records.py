"""Validation reproduction gate over every fit, then exp-49-compatible records with test logits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from imbalance_benchmark.common import RUN_RECORD_NAME, write_json

from intended import DATASETS
from intended.fit_lr import disalign_artifacts

from mitigation.train import EvalSplit, RunMeta, evaluate_and_record
from mitigation.train.stage2 import disalign_eval_logits

from disalign_revision import METHOD, REPORT_DIR, SAME_BA_PP, Fit, fit_dir, record_dir
from disalign_revision.calibrators import load_calibrator, read_audit
from disalign_revision.inputs import SplitData, load_readout, load_split_data, score
from disalign_revision.selection import load_lock, planned_fits

__all__ = [
    "REPRODUCTION_NAME",
    "check_reproduction",
    "passed_reproduction",
    "write_records",
]

REPRODUCTION_NAME = "reproduction.json"
_CPU = torch.device("cpu")


def _audited_scores(config: dict[str, Any], lock: dict[str, Any]) -> dict[Fit, float]:
    """Validation BA of every planned fit; raises if any fit is missing."""
    planned = planned_fits(lock)
    audits = {fit: read_audit(config, fit, lock["fingerprint"]) for fit in planned}
    missing = [str(fit) for fit, audit in audits.items() if audit is None]
    if missing:
        raise ValueError(f"{len(missing)} missing fits: {', '.join(missing)}")
    return {fit: audit["validation_ba"] for fit, audit in audits.items() if audit}


def _dataset_check(config: dict[str, Any], report_dir: Path) -> dict[str, Any]:
    lock = load_lock(config, report_dir)
    found = _audited_scores(config, lock)
    differences = [
        abs(found[fit] - expected)
        for fit, expected in planned_fits(lock).items()
        if expected is not None
    ]
    return {
        "fingerprint": lock["fingerprint"],
        "fits": len(found),
        "imbalanced_fits": len(differences),
        "max_abs_difference_pp": max(differences),
        "passed": all(difference <= SAME_BA_PP for difference in differences),
    }


def check_reproduction(
    configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR
) -> dict[str, Any]:
    """Compare every imbalanced fit's validation BA with its diagnostic score, on both datasets."""
    checks = {c["dataset"]["name"]: _dataset_check(c, report_dir) for c in configs}
    if set(checks) != set(DATASETS):
        raise ValueError(f"the gate needs both datasets, not {sorted(checks)}")
    result = {
        "tolerance_pp": SAME_BA_PP,
        "fits": sum(check["fits"] for check in checks.values()),
        "passed": all(check["passed"] for check in checks.values()),
        "datasets": checks,
    }
    write_json(report_dir / REPRODUCTION_NAME, result)
    return result


def passed_reproduction(
    configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR
) -> dict[str, Any]:
    """The stored gate; raises unless it passed under the current locks of both datasets."""
    path = report_dir / REPRODUCTION_NAME
    gate = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    marks = {n: c["fingerprint"] for n, c in gate.get("datasets", {}).items()}
    current = {
        c["dataset"]["name"]: load_lock(c, report_dir)["fingerprint"] for c in configs
    }
    if not gate.get("passed") or marks != current:
        raise ValueError(f"validation reproduction missing, failed or stale: {path}")
    return gate


def _record(data: SplitData, fit: Fit, audited: float) -> None:
    readout, evals = load_readout(data, fit), data.evals
    artifacts = disalign_artifacts(readout.arm, evals, readout.head)
    fitted = load_calibrator(fit_dir(data.config, fit))
    validation, test = disalign_eval_logits(artifacts, *fitted, _CPU)
    if not abs(score(evals, validation) - audited) <= SAME_BA_PP:
        raise ValueError(f"{fit}: validation BA differs from the audited fit")
    directory = record_dir(data.config, fit)
    directory.mkdir(parents=True, exist_ok=True)
    counts = dict(zip(data.names, readout.arm.counts.tolist()))
    evaluate_and_record(
        directory,
        RunMeta(data.config, METHOD, fit.gamma, fit.arm, counts),
        EvalSplit(validation, evals.val_y, evals.val_id),
        EvalSplit(test, evals.test_y, evals.test_id),
    )


def write_records(configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR) -> int:
    """Records of every calibrator without one; refuses before the gate passed on both datasets."""
    passed_reproduction(configs, report_dir)
    written = 0
    for config in configs:
        audited = _audited_scores(config, load_lock(config, report_dir))
        pending = [
            fit
            for fit in audited
            if not (record_dir(config, fit) / RUN_RECORD_NAME).is_file()
        ]
        for split in sorted({fit.split for fit in pending}):
            data = load_split_data(config, split, with_test=True)
            for fit in (fit for fit in pending if fit.split == split):
                _record(data, fit, audited[fit])
        written += len(pending)
    return written

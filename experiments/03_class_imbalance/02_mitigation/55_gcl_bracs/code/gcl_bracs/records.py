"""Validation reproduction gate, then the standard run records with test logits.

The gate compares the six refitted diagnostic allocations (rho = 100, splits 0-2, draws 1-2) with
the diagnostic's ``slow_matched_mix/matched`` validation scores. Records are written only after it
passed; each record's validation BA must equal its fit's audited score.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from imbalance_benchmark.common import RUN_RECORD_NAME, write_json

from mitigation.methods import CosineHead
from mitigation.train import EvalSplit, RunMeta, evaluate_and_record, head_logits

from centre import N_DRAWS

from efficient_lora import AUDIT_NAME, record_dir
from efficient_lora.readout.mlr import load_split

from gcl_bracs import (
    ARMS,
    FIDELITY,
    FIDELITY_KEY,
    REPORT_DIR,
    REPRODUCTION,
    REPRODUCTION_MAX_PP,
    REPRODUCTION_MEAN_PP,
    SCALE,
    SPLITS,
    Run,
    run_root,
)
from gcl_bracs.fit import FEATURES, HEAD, score

__all__ = [
    "REPRODUCTION_NAME",
    "check_reproduction",
    "read_json",
    "reproduction",
    "write_records",
]

REPRODUCTION_NAME = "reproduction.json"
METHOD = "gcl"
_SAME_BA_PP = 1e-9


def read_json(path: Path) -> dict[str, Any]:
    """Parsed JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def check_reproduction(found: list[float], reference: list[float]) -> dict[str, Any]:
    """Differences in pp; passes iff |mean| <= 0.25 and every |difference| <= 0.5."""
    differences = np.asarray(found) - np.asarray(reference)
    mean, worst = float(differences.mean()), float(np.abs(differences).max())
    return {
        "differences": differences.tolist(),
        "mean_difference": mean,
        "max_abs_difference": worst,
        "passed": abs(mean) <= REPRODUCTION_MEAN_PP and worst <= REPRODUCTION_MAX_PP,
    }


def reproduction(
    config: dict[str, Any], report_dir: Path = REPORT_DIR
) -> dict[str, Any]:
    """Compare the six refits' validation BA with the diagnostic and write ``reproduction.json``."""
    reference = read_json(FIDELITY)[FIDELITY_KEY]["by_split_draw"]
    found = [
        read_json(run_root(config, Run(s, d, "r100")) / AUDIT_NAME)["val_ba"]
        for s, d in REPRODUCTION
    ]
    result = {
        "allocations": [list(key) for key in REPRODUCTION],
        "found": found,
        "reference": reference,
        "reference_mean": float(np.mean(reference)),
        "found_mean": float(np.mean(found)),
        **check_reproduction(found, reference),
    }
    write_json(report_dir / REPRODUCTION_NAME, result)
    return result


def _record(config: dict[str, Any], run: Run, split_data: tuple[Any, ...]) -> None:
    names, evals = split_data
    root = run_root(config, run)
    audit = read_json(root / AUDIT_NAME)
    stored = torch.load(root / FEATURES, map_location="cpu", weights_only=False)
    for key in ("val_y", "test_y"):
        if not np.array_equal(stored[key], getattr(evals, key)):
            raise ValueError(f"{run}: {key} differs from the evaluation partition")
    head = CosineHead(stored["train"].shape[1], len(names))
    head.load_state_dict(torch.load(root / HEAD, map_location="cpu", weights_only=True))
    cases = evals.val_id["case_id"].astype(str).to_numpy()
    if (
        abs(score(head, stored["validation"], evals.val_y, cases) - audit["val_ba"])
        > _SAME_BA_PP
    ):
        raise ValueError(f"{run}: validation BA differs from the audited fit")
    counts = dict(zip(names, (int(c) for c in stored["counts"])))
    out_dir = record_dir(config, run.split, run.arm, METHOD, run.draw)
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluate_and_record(
        out_dir,
        RunMeta(config, METHOD, None, run.arm, counts),
        EvalSplit(
            head_logits(head, stored["validation"], SCALE), evals.val_y, evals.val_id
        ),
        EvalSplit(
            head_logits(head, stored["test"], SCALE), evals.test_y, evals.test_id
        ),
    )


def write_records(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> int:
    """Run records of every finished fit without one; refuses before a passed reproduction."""
    gate = report_dir / REPRODUCTION_NAME
    if not gate.is_file() or not read_json(gate)["passed"]:
        raise ValueError(f"validation reproduction missing or failed: {gate}")
    written = 0
    for split in SPLITS:
        _, names, evals = load_split(config, split)
        for run in (Run(split, d, a) for d in range(N_DRAWS) for a in ARMS):
            done = (
                record_dir(config, split, run.arm, METHOD, run.draw) / RUN_RECORD_NAME
            )
            if not done.is_file():
                _record(config, run, (names, evals))
                written += 1
    return written

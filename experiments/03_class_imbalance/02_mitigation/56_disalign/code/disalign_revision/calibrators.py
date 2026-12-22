"""CPU stage: fit and cache every unique calibrator of one split without test data."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from imbalance_benchmark.common import write_json

from intended.fit_lr import disalign_artifacts

from lora_ablation import init_seed

from mitigation.methods import DisAlign
from mitigation.train.stage2 import disalign_eval_logits, fit_disalign

from disalign_revision import REPORT_DIR, Fit, fit_dir
from disalign_revision.inputs import SplitData, load_readout, load_split_data, score
from disalign_revision.selection import load_lock, planned_fits

__all__ = ["fit_split", "load_calibrator", "read_audit"]

AUDIT = "audit.json"
CALIBRATOR = "calibrator.pt"
_CPU = torch.device("cpu")

logger = logging.getLogger(__name__)


def read_audit(
    config: dict[str, Any], fit: Fit, fingerprint: str
) -> dict[str, Any] | None:
    """The finished fit's audit, ``None`` if pending; refused under another lock."""
    path = fit_dir(config, fit) / AUDIT
    if not path.is_file():
        return None
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit["fingerprint"] != fingerprint:
        raise ValueError(f"calibrator from another protocol: {path}")
    return audit


def load_calibrator(directory: Path) -> tuple[nn.Linear, DisAlign]:
    """The cached frozen head and its fitted calibration."""
    stored = torch.load(directory / CALIBRATOR, map_location="cpu", weights_only=True)
    classes, dim = stored["head"]["weight"].shape
    head, calibration = nn.Linear(dim, classes), DisAlign(dim, classes)
    head.load_state_dict(stored["head"])
    calibration.load_state_dict(stored["calibration"])
    return head, calibration


def _fit(data: SplitData, fit: Fit, fingerprint: str) -> dict[str, Any]:
    readout = load_readout(data, fit)
    artifacts = disalign_artifacts(readout.arm, data.evals, readout.head)
    seed = init_seed(fit.split, fit.draw)
    head, calibration = fit_disalign(
        artifacts, fit.gamma, len(data.names), data.config, _CPU, seed
    )
    validation, _ = disalign_eval_logits(artifacts, head, calibration, _CPU)
    directory = fit_dir(data.config, fit)
    directory.mkdir(parents=True, exist_ok=True)
    states = {"head": head.state_dict(), "calibration": calibration.state_dict()}
    torch.save(states, directory / CALIBRATOR)
    return {
        "fit": fit._asdict(),
        "fingerprint": fingerprint,
        "validation_ba": score(data.evals, validation),
        "class_counts": readout.arm.counts.tolist(),
        "penalty": readout.penalty,
        "seed": seed,
        "recipe": data.config["mitigation"]["train"]["stage2"],
    }


def fit_split(
    config: dict[str, Any],
    split: int,
    draws: Iterable[int],
    report_dir: Path = REPORT_DIR,
) -> int:
    """Fit the split's missing calibrators; the audit is written last, so interrupted fits rerun."""
    lock = load_lock(config, report_dir)
    mark, wanted = lock["fingerprint"], set(draws)
    pending = [
        fit
        for fit in planned_fits(lock)
        if fit.split == split
        and fit.draw in wanted
        and read_audit(config, fit, mark) is None
    ]
    if not pending:
        return 0
    data = load_split_data(config, split)
    for fit in pending:
        audit = _fit(data, fit, mark)
        write_json(fit_dir(config, fit) / AUDIT, audit)
        logger.info("%s: validation BA %.4f", fit, audit["validation_ba"])
    return len(pending)

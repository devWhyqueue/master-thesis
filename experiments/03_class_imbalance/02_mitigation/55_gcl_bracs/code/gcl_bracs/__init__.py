"""Protocol constants, config loading, run list and paths of exp-55: the revised two-stage GCL on BRACS.

The recipe is the exp-49 GCL diagnostic's ``slow_matched_mix`` encoder with its ``matched`` classifier:
25 LoRA updates of a 600-step cosine schedule with mixup and the paper's normalized, clipped cloud,
then a new cosine head on the frozen adapted features with the authors' CBEN sampler and a weaker
cloud. The merged config is exp-49's (exp-41's recipes and every source output root) with this
study's outputs and protocol id; exp-49's output root is kept as ``intended_outputs``.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import copy
from pathlib import Path
from typing import Any, NamedTuple

from imbalance_benchmark.common import REPO_ROOT, load_config, output_root

from centre import N_DRAWS

from mitigation import LORA_TARGET_REGEX, gcl_constants, lora_constants, train_hparams

from intended import STAGE2_RECIPE, load_protocol_config, validate_protocol

__all__ = [
    "ADAPTER_LR",
    "ARMS",
    "EXP49_ANALYSIS",
    "FIDELITY",
    "FIDELITY_KEY",
    "HEAD_LR",
    "MAX_STEPS",
    "MIX_SEED_BASE",
    "PROTOCOL_ID",
    "REPORT_DIR",
    "REPRODUCTION",
    "REPRODUCTION_MAX_PP",
    "REPRODUCTION_MEAN_PP",
    "SCALE",
    "SPLITS",
    "STAGE1_SIGMA",
    "STAGE2_SIGMA",
    "STEPS",
    "Run",
    "load_study_config",
    "run_root",
    "tasks",
]

PROTOCOL_ID = "gcl-bracs-v1"
ARMS = ("r1", "r100")
SPLITS = (0, 1, 2)
STEPS = 25
MAX_STEPS = 600
ADAPTER_LR = 1e-5
HEAD_LR = 1e-4
STAGE1_SIGMA = 0.05
STAGE2_SIGMA = 0.01
SCALE = 30.0
MIX_SEED_BASE = 17_000
REPRODUCTION = tuple((s, d) for s in SPLITS for d in (1, 2))
REPRODUCTION_MEAN_PP = 0.25
REPRODUCTION_MAX_PP = 0.5
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"
_MITIGATION = REPO_ROOT / "experiments/03_class_imbalance/02_mitigation"
EXP49_ANALYSIS = _MITIGATION / "49_intended_mitigation/report/analysis.json"
FIDELITY = _MITIGATION / "49_intended_mitigation/diagnostics/gcl/fidelity.json"
FIDELITY_KEY = "slow_matched_mix/matched"
_LORA = (8, 16, 0.0, LORA_TARGET_REGEX)
_GCL = (SCALE, 0.9999, 1e-5)


class Run(NamedTuple):
    """One complete two-stage fit: where in the design and at which class ratio."""

    split: int
    draw: int
    arm: str


def tasks() -> list[Run]:
    """Every split, draw and arm, in array-index order (split-major, then draw, then arm)."""
    return [Run(s, d, a) for s in SPLITS for d in range(N_DRAWS) for a in ARMS]


def _validate(config: dict[str, Any]) -> None:
    if config["study"].get("id") != PROTOCOL_ID:
        raise ValueError(
            f"protocol id {config['study'].get('id')!r}; need {PROTOCOL_ID!r}"
        )
    if config["dataset"]["name"] != "bracs":
        raise ValueError("exp-55 covers BRACS only")
    if lora_constants(config) != _LORA:
        raise ValueError(f"LoRA constants differ from exp-41: {lora_constants(config)}")
    if gcl_constants(config) != _GCL:
        raise ValueError(f"GCL constants differ from exp-41: {gcl_constants(config)}")
    if train_hparams(config, "stage2")._asdict() != {
        **STAGE2_RECIPE,
        "micro_batch": None,
    }:
        raise ValueError(f"stage-2 recipe differs: {train_hparams(config, 'stage2')}")


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Own YAML over exp-49's validated merged config; exp-49's output root is kept as ``intended_outputs``."""
    own = load_config(path)
    config = copy.deepcopy(load_protocol_config(REPO_ROOT / own["intended_config"]))
    validate_protocol(config)
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": own["paths"]["outputs"]}
    config["study"] = copy.deepcopy(own["protocol"])
    _validate(config)
    return config


def run_root(config: dict[str, Any], run: Run) -> Path:
    """Feature, head and audit directory of one two-stage fit."""
    return (
        output_root(config)
        / "runs"
        / f"split={run.split}"
        / run.arm
        / f"draw_{run.draw}"
    )

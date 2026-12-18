"""Protocol constants and config loading of exp-53: does LoRA adaptation help cRT on TCGA-UT?

One stage-one recipe (exp-52's A: random head, adapter and head lr 1e-4, ordinary CE, empirical
sampling) adapts Virchow2 with LoRA on TCGA-UT over a 1,200-step cosine schedule; checkpoints at 150,
600 and 1,200 steps are read out with exp-49's balanced MLR. The unadapted candidate is the
pretrained representation itself (step 0), whose balanced readout is exp-49's frozen BS (s = 1).
Training, extraction, readout and paths are exp-52's code, called with this study's config.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import copy
from pathlib import Path
from typing import Any

from imbalance_benchmark.common import REPO_ROOT, load_config

from mitigation import LORA_TARGET_REGEX, lora_constants

from intended import load_protocol_config, validate_protocol

__all__ = [
    "ARM",
    "CHECKPOINTS",
    "EXP49_ANALYSIS",
    "MAX_STEPS",
    "PROTOCOL_ID",
    "RECIPE",
    "REPORT_DIR",
    "SCREEN_DRAW",
    "SPLITS",
    "STEP0",
    "STOP_MIN_GAIN_PP",
    "STOP_MIN_SPLITS",
    "load_study_config",
]

PROTOCOL_ID = "efficient-lora-tcga-v1"
RECIPE = "A"
ARM = "r100"
SCREEN_DRAW = 0
SPLITS = (0, 1, 2)
STEP0 = 0
MAX_STEPS = 1200
CHECKPOINTS = (150, 600, 1200)
STOP_MIN_GAIN_PP = 1.0
STOP_MIN_SPLITS = 2
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"
EXP49_ANALYSIS = (
    REPO_ROOT
    / "experiments/03_class_imbalance/02_mitigation/49_intended_mitigation/report/analysis.json"
)
_SOURCE_RECIPE = {"batch_size": 256, "steps": 2400, "lr": 1e-4, "weight_decay": 1e-4}
_LORA = (8, 16, 0.0, LORA_TARGET_REGEX)


def _validate(config: dict[str, Any]) -> None:
    if config["study"].get("id") != PROTOCOL_ID:
        raise ValueError(
            f"protocol id {config['study'].get('id')!r}; need {PROTOCOL_ID!r}"
        )
    if config["dataset"]["name"] != "tcga_ut":
        raise ValueError("exp-53 covers TCGA-UT only")
    stage1 = config["mitigation"]["train"]["stage1"]
    if {k: float(stage1[k]) for k in _SOURCE_RECIPE} != _SOURCE_RECIPE:
        raise ValueError(f"source stage-one recipe changed: {stage1}")
    if lora_constants(config) != _LORA:
        raise ValueError(f"LoRA constants differ from exp-43: {lora_constants(config)}")


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Own YAML over exp-49's validated merged config; exp-49's output root is kept as ``intended_outputs``."""
    own = load_config(path)
    source = Path(own["intended_config"])
    config = copy.deepcopy(
        load_protocol_config(source if source.is_absolute() else REPO_ROOT / source)
    )
    validate_protocol(config)
    config["intended_outputs"] = config["paths"]["outputs"]
    config["paths"] = {"outputs": own["paths"]["outputs"]}
    config["study"] = copy.deepcopy(own["protocol"])
    _validate(config)
    return config

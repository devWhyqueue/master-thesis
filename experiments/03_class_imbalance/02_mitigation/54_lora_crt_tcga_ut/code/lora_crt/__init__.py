"""Protocol constants and config loading of exp-54: cRT with LoRA adaptation on TCGA-UT, measured on test.

exp-53's validation screening selected recipe A at step 150 of a 1,200-step cosine schedule in every
split, but stopped (mean validation gain 0.97 pp < 1 pp). This study fixes that candidate and trains it
on all 30 draws at rho 1 and rho 100; each run is read out with exp-49's balanced MLR and compared
with exp-49's frozen CE and BS records. Training, extraction, readout and paths are exp-52's code.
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
    "ARMS",
    "EXP49_ANALYSIS",
    "EXP53_ANALYSIS",
    "MAX_STEPS",
    "PROTOCOL_ID",
    "RECIPE",
    "REPORT_DIR",
    "SPLITS",
    "STEP",
    "load_study_config",
]

PROTOCOL_ID = "lora-crt-tcga-v1"
RECIPE = "A"
STEP = 150
MAX_STEPS = 1200
ARMS = ("r1", "r100")
SPLITS = (0, 1, 2)
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"
_MITIGATION = REPO_ROOT / "experiments/03_class_imbalance/02_mitigation"
EXP49_ANALYSIS = _MITIGATION / "49_intended_mitigation/report/analysis.json"
EXP53_ANALYSIS = _MITIGATION / "53_efficient_lora_tcga_ut/report/analysis.json"
_LORA = (8, 16, 0.0, LORA_TARGET_REGEX)


def _validate(config: dict[str, Any]) -> None:
    if config["study"].get("id") != PROTOCOL_ID:
        raise ValueError(
            f"protocol id {config['study'].get('id')!r}; need {PROTOCOL_ID!r}"
        )
    if config["dataset"]["name"] != "tcga_ut":
        raise ValueError("exp-54 covers TCGA-UT only")
    if lora_constants(config) != _LORA:
        raise ValueError(f"LoRA constants differ from exp-43: {lora_constants(config)}")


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

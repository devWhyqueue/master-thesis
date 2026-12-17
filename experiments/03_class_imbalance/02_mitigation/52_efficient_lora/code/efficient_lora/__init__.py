"""Protocol constants, config loading and paths of the efficient-LoRA pilot (exp-52, BRACS only).

Two stage-one recipes (A: shorter training, B: conservative adaptation from the frozen CE MLR)
adapt Virchow2 with LoRA and ordinary CE; each checkpoint's frozen representation is read out
with exp-49's balanced multinomial logistic regression (full balancing, nine-value lambda grid,
validation selection). The merged config is exp-49's (which carries exp-41's training recipe
and every source output root) with this study's outputs and protocol id.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import copy
from pathlib import Path
from typing import Any, NamedTuple

from imbalance_benchmark.common import REPO_ROOT, load_config, output_root

from analyze.paths import run_dir
from mitigation import LORA_TARGET_REGEX, lora_constants

from intended import load_protocol_config, lr_paths, validate_protocol

__all__ = [
    "ARMS",
    "AUDIT_NAME",
    "BALANCE_POWER",
    "BATCH_SIZE",
    "CHECKPOINTS",
    "EARLY_TOLERANCE_PP",
    "GATE_DRAWS",
    "GATE_MIN_GAIN_PP",
    "GATE_MIN_SPLITS",
    "MAX_STEPS",
    "PROTOCOL_ID",
    "RECIPES",
    "REFERENCE_POINTS",
    "REPORT_DIR",
    "SCREEN_ARM",
    "SCREEN_DRAW",
    "TIE_ORDER",
    "WEIGHT_DECAY",
    "Recipe",
    "Seeds",
    "checkpoint_file",
    "frozen_dir",
    "load_study_config",
    "record_dir",
    "run_root",
    "seeds",
    "study_file",
]

PROTOCOL_ID = "efficient-lora-v1"
AUDIT_NAME = "audit.json"
ARMS = ("r1", "r100")
SCREEN_ARM = "r100"
SCREEN_DRAW = 0
GATE_DRAWS = (1, 2)
MAX_STEPS = 150
CHECKPOINTS = (25, 75, 150)
BATCH_SIZE = 256
WEIGHT_DECAY = 1e-4
BALANCE_POWER = 1.0
EARLY_TOLERANCE_PP = 0.25
GATE_MIN_GAIN_PP = 1.0
GATE_MIN_SPLITS = 2
ADAPTER_SEED_BASE = 520_000
HEAD_SEED_BASE = 530_000
REPORT_DIR = Path(__file__).resolve().parents[2] / "report"
_SOURCE_RECIPE = {"batch_size": 256, "steps": 600, "lr": 1e-4, "weight_decay": 1e-4}
_LORA = (8, 16, 0.0, LORA_TARGET_REGEX)
REFERENCE_POINTS = {
    "ref:r1": 40.35890932232313,
    "ref:r100": 36.05108693532805,
    "bs:r100": 38.72255502540857,
}


class Recipe(NamedTuple):
    """One stage-one training configuration: head initialization and per-group learning rates."""

    name: str
    head_init: str
    adapter_lr: float
    head_lr: float


RECIPES = {
    "A": Recipe("A", "random", 1e-4, 1e-4),
    "B": Recipe("B", "frozen_ce", 1e-5, 1e-4),
}
TIE_ORDER = ("B", "A")


class Seeds(NamedTuple):
    """Explicit seeds of one (split, draw): adapter init, head init, row sampler."""

    adapter: int
    head: int
    sampler: int


def seeds(split: int, draw: int) -> Seeds:
    """Seeds shared by both recipes of a (split, draw); the sampler keeps exp-41's draw seed."""
    offset = 100 * split + draw
    return Seeds(ADAPTER_SEED_BASE + offset, HEAD_SEED_BASE + offset, draw)


def _validate(config: dict[str, Any]) -> None:
    if config["study"].get("id") != PROTOCOL_ID:
        raise ValueError(
            f"protocol id {config['study'].get('id')!r}; need {PROTOCOL_ID!r}"
        )
    if config["dataset"]["name"] != "bracs":
        raise ValueError("exp-52 covers BRACS only")
    stage1 = config["mitigation"]["train"]["stage1"]
    if {k: float(stage1[k]) for k in _SOURCE_RECIPE} != _SOURCE_RECIPE:
        raise ValueError(f"source stage-one recipe changed: {stage1}")
    if lora_constants(config) != _LORA:
        raise ValueError(f"LoRA constants differ from exp-41: {lora_constants(config)}")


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
    config["slurm"] = {**config["slurm"], **own.get("slurm", {})}
    _validate(config)
    return config


def study_file(config: dict[str, Any], name: str) -> Path:
    """A study-level JSON (selection lock, gate decision) under the output root."""
    return output_root(config) / name


def run_root(
    config: dict[str, Any], split: int, arm: str, recipe: str, draw: int
) -> Path:
    """Checkpoint/audit directory of one LoRA training run."""
    return (
        output_root(config)
        / "lora"
        / f"split={split}"
        / f"{arm}_{recipe}"
        / f"draw_{draw}"
    )


def record_dir(
    config: dict[str, Any], split: int, arm: str, method: str, draw: int
) -> Path:
    """Standard run record of a locked candidate (``lora``) or the original-LoRA MLR (``ref``)."""
    root = output_root(config) / "records" / f"split={split}"
    return run_dir({"root": root, "results": root / "results"}, arm, method, None, draw)


def frozen_dir(
    config: dict[str, Any],
    split: int,
    arm: str,
    method: str,
    param: float | None,
    draw: int,
) -> Path:
    """An exp-49 frozen-feature record (CE, BS); never written here."""
    paths = lr_paths({**config, "paths": {"outputs": config["intended_outputs"]}})
    return run_dir(paths[split], arm, method, param, draw)


def checkpoint_file(root: Path, kind: str, step: int) -> Path:
    """``ckpt`` (train/val embeddings, adapter, head) or ``test`` (locked test embeddings) of a step."""
    return root / f"{kind}_{step}.pt"

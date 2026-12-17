"""Command-line entry point for the efficient-LoRA pilot (exp-52)."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from centre import N_DRAWS

from efficient_lora import load_study_config
from efficient_lora.readout.reference import check_reference, fit_reference
from efficient_lora.readout.sweep import sweep_split
from efficient_lora.report import run_analyze
from efficient_lora.training.resume import PHASES, phase_tasks, run_task
from efficient_lora.selection import lock_selection, run_gate

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="study config")
    commands = parser.add_subparsers(dest="command", required=True)
    reference = commands.add_parser(
        "reference", help="CPU: original-LoRA matched MLR of one split"
    )
    reference.add_argument("--split", type=int, required=True, choices=(0, 1, 2))
    reference.add_argument("--draw", type=int, choices=range(N_DRAWS))
    commands.add_parser(
        "check-reference", help="all 60 reference refits reproduce issue #12"
    )
    train = commands.add_parser("train", help="GPU: one run of a phase (array index)")
    train.add_argument("--phase", required=True, choices=PHASES)
    train.add_argument("--task-index", type=int, required=True)
    mlr = commands.add_parser(
        "mlr", help="CPU: readout of every finished checkpoint of one split"
    )
    mlr.add_argument("--split", type=int, required=True, choices=(0, 1, 2))
    commands.add_parser(
        "select", help="lock (recipe, step) per split from draw-0 validation"
    )
    commands.add_parser("gate", help="advancement gate on draws 1-2")
    commands.add_parser(
        "analyze", help="pilot summary, and the confirmation after a passed gate"
    )
    return parser


def _passed(path: Path) -> bool:
    passed = bool(json.loads(path.read_text(encoding="utf-8"))["passed"])
    logger.info("%s: passed=%s", path, passed)
    return passed


def _reference(config: dict[str, Any], args: argparse.Namespace) -> None:
    draws = list(range(N_DRAWS)) if args.draw is None else [args.draw]
    fit_reference(config, args.split, draws)


def _check(config: dict[str, Any], _: argparse.Namespace) -> None:
    if not _passed(check_reference(config)):
        raise SystemExit(1)


def _train(config: dict[str, Any], args: argparse.Namespace) -> None:
    spec = phase_tasks(config, args.phase)[args.task_index]
    logger.info("%s: %s", spec, run_task(config, spec))


def _gate(config: dict[str, Any], _: argparse.Namespace) -> None:
    if not _passed(check_reference(config)):
        raise SystemExit("reference refits do not reproduce issue #12; gate not run")
    _passed(run_gate(config))


_COMMANDS: dict[str, Callable[[dict[str, Any], argparse.Namespace], object]] = {
    "reference": _reference,
    "check-reference": _check,
    "train": _train,
    "mlr": lambda config, args: logger.info(
        "%d new readouts", sweep_split(config, args.split)
    ),
    "select": lambda config, _: logger.info("locked: %s", lock_selection(config)),
    "gate": _gate,
    "analyze": lambda config, _: logger.info("analysis: %s", run_analyze(config)),
}


def main(argv: list[str] | None = None) -> None:
    """Dispatch one subcommand; a failed check exits non-zero."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    _COMMANDS[args.command](load_study_config(Path(args.config)), args)


if __name__ == "__main__":
    main()

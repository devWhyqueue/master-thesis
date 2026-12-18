"""Command-line entry point for exp-53 (LoRA adaptation before cRT on TCGA-UT)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import torch

from centre import N_DRAWS

from efficient_lora.training.resume import run_task

from lora_tcga import SPLITS, load_study_config
from lora_tcga.analyze import run_analyze
from lora_tcga.screen import PHASES, lock_selection, phase_tasks, sweep_split

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="study config")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="GPU: one run of a phase (array index)")
    train.add_argument("--phase", required=True, choices=PHASES)
    train.add_argument("--task-index", type=int, required=True)
    mlr = commands.add_parser(
        "mlr",
        help="CPU: step-0 check and readout of every finished checkpoint of a split",
    )
    mlr.add_argument("--split", type=int, required=True, choices=SPLITS)
    mlr.add_argument("--draw", type=int, choices=range(N_DRAWS))
    commands.add_parser(
        "select", help="lock per-split selection and apply the stop rule"
    )
    commands.add_parser(
        "analyze",
        help="screening summary, and the confirmation after a passed stop rule",
    )
    return parser


def _train(config: dict[str, Any], args: argparse.Namespace) -> None:
    spec = phase_tasks(config, args.phase)[args.task_index]
    logger.info("%s: %s", spec, run_task(config, spec))


def _mlr(config: dict[str, Any], args: argparse.Namespace) -> None:
    draws = None if args.draw is None else {args.draw}
    logger.info("%d new readouts", sweep_split(config, args.split, draws))


_COMMANDS: dict[str, Callable[[dict[str, Any], argparse.Namespace], object]] = {
    "train": _train,
    "mlr": _mlr,
    "select": lambda config, _: logger.info("locked: %s", lock_selection(config)),
    "analyze": lambda config, _: logger.info("analysis: %s", run_analyze(config)),
}


def main(argv: list[str] | None = None) -> None:
    """Dispatch one subcommand."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    torch.multiprocessing.set_sharing_strategy("file_system")
    _COMMANDS[args.command](load_study_config(Path(args.config)), args)


if __name__ == "__main__":
    main()

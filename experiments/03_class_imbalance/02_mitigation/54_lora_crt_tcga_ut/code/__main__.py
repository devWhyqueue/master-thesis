"""Command-line entry point for exp-54 (LoRA cRT on TCGA-UT, measured on test)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import torch

from efficient_lora.training.resume import run_task

from lora_crt import load_study_config
from lora_crt.analyze import run_analyze
from lora_crt.runs import shard, sweep_shard, task, write_lock

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="study config")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "lock", help="copy exp-53's A150 selection as this study's lock"
    )
    train = commands.add_parser("train", help="GPU: one run (array index 0-59)")
    train.add_argument("--task-index", type=int, required=True)
    mlr = commands.add_parser("mlr", help="CPU: readout of one shard (index 0-29)")
    mlr.add_argument("--task-index", type=int, required=True)
    commands.add_parser("analyze", help="paired bootstrap, checks and report fragments")
    return parser


def _train(config: dict[str, Any], args: argparse.Namespace) -> None:
    spec = task(config, args.task_index)
    logger.info("%s: %s", spec, run_task(config, spec))


def _mlr(config: dict[str, Any], args: argparse.Namespace) -> None:
    split, draw = shard(args.task_index)
    logger.info("%d new records", sweep_shard(config, split, draw))


_COMMANDS: dict[str, Callable[[dict[str, Any], argparse.Namespace], object]] = {
    "lock": lambda config, _: logger.info("locked: %s", write_lock(config)),
    "train": _train,
    "mlr": _mlr,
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

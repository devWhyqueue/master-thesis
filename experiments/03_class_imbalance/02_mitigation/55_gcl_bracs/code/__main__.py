"""Command-line entry point for exp-55 (revised two-stage GCL on BRACS)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from gcl_bracs import load_study_config, tasks
from gcl_bracs.analyze import run_analyze
from gcl_bracs.fit import fit_run
from gcl_bracs.records import reproduction, write_records

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="study config")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="GPU: one two-stage fit (array index 0-59)")
    fit.add_argument("--task-index", type=int, required=True, choices=range(60))
    commands.add_parser("reproduce", help="validation reproduction gate (six fits)")
    commands.add_parser("record", help="run records with test logits, after the gate")
    commands.add_parser("analyze", help="paired bootstrap, checks and tables")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Dispatch one subcommand; a failed reproduction exits non-zero."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    torch.multiprocessing.set_sharing_strategy("file_system")
    config = load_study_config(Path(args.config))
    if args.command == "fit":
        run = tasks()[args.task_index]
        logger.info("%s: %s", run, fit_run(config, run))
    elif args.command == "reproduce":
        result = reproduction(config)
        logger.info("reproduction: %s", result)
        if not result["passed"]:
            raise SystemExit(1)
    elif args.command == "record":
        logger.info("%d new records", write_records(config))
    else:
        logger.info("analysis: %s", run_analyze(config))


if __name__ == "__main__":
    main()

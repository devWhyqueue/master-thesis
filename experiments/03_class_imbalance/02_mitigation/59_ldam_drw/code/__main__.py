"""Command-line entry point for exp-59 (LDAM-DRW on the frozen readout)."""

from __future__ import annotations

import argparse
import logging

import _bootstrap  # noqa: F401

from centre import N_DRAWS, N_SPLITS

from ldam_readout import load_study_config
from ldam_readout.analyze import run_analyze, write_tables
from ldam_readout.fit import fit_shard
from ldam_readout.screen import lock_start, run_screen

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", action="append", required=True, help="repeat for analyze"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    screen = commands.add_parser(
        "screen", help="start and budget screen of one (split, draw)"
    )
    fit = commands.add_parser("fit", help="fit one (split, draw)")
    for command in (screen, fit):
        command.add_argument(
            "--split", type=int, required=True, choices=range(N_SPLITS)
        )
        command.add_argument("--draw", type=int, required=True, choices=range(N_DRAWS))
    commands.add_parser("lock", help="lock the reweighting start")
    commands.add_parser("analyze", help="paired bootstrap, checks and tables")
    commands.add_parser("tables", help="render the tables from the stored analysis")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Dispatch one subcommand."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    configs = [load_study_config(path) for path in args.config]
    if args.command == "analyze":
        logger.info("analysis: %s", run_analyze(configs))
        return
    if args.command == "tables":
        logger.info("tables: %s", write_tables())
        return
    for config in configs:
        if args.command == "screen":
            fitted = run_screen(config, args.split, args.draw)
            logger.info("%d new screen candidates", fitted)
        elif args.command == "lock":
            logger.info("start locked in %s", lock_start(config))
        else:
            logger.info("%d new fits", fit_shard(config, args.split, args.draw))


if __name__ == "__main__":
    main()

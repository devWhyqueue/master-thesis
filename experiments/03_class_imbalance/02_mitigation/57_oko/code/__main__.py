"""Command-line entry point for exp-57 (OKO set learning on the frozen readout)."""

from __future__ import annotations

import argparse
import logging

import _bootstrap  # noqa: F401

from centre import N_DRAWS, N_SPLITS

from oko_readout import load_study_config
from oko_readout.analyze import run_analyze, write_tables
from oko_readout.fit import fit_shard
from oko_readout.screen import lock_multiplier, run_screen

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="study config (repeat for analyze)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    screen = commands.add_parser("screen", help="set-count check of one (split, draw)")
    fit = commands.add_parser("fit", help="fit one (split, draw)")
    for command in (screen, fit):
        command.add_argument(
            "--split", type=int, required=True, choices=range(N_SPLITS)
        )
        command.add_argument("--draw", type=int, required=True, choices=range(N_DRAWS))
    commands.add_parser("lock", help="lock the number of sampled sets")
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
    elif args.command == "tables":
        logger.info("tables: %s", write_tables())
    for config in configs:
        if args.command == "screen":
            logger.info(
                "%d new set-count fits", run_screen(config, args.split, args.draw)
            )
        elif args.command == "lock":
            logger.info("set count locked in %s", lock_multiplier(config))
        elif args.command == "fit":
            logger.info("%d new fits", fit_shard(config, args.split, args.draw))


if __name__ == "__main__":
    main()

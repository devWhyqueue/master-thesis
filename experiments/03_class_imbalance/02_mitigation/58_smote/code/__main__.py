"""Command-line entry point for exp-58 (SMOTE on the frozen readout)."""

from __future__ import annotations

import argparse
import logging

import _bootstrap  # noqa: F401

from centre import N_DRAWS, N_SPLITS

from smote_readout import load_study_config
from smote_readout.analyze import run_analyze, write_tables
from smote_readout.fit import fit_shard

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
    fit = commands.add_parser("fit", help="fit one (split, draw)")
    fit.add_argument("--split", type=int, required=True, choices=range(N_SPLITS))
    fit.add_argument("--draw", type=int, required=True, choices=range(N_DRAWS))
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
    else:
        for config in configs:
            logger.info("%d new fits", fit_shard(config, args.split, args.draw))


if __name__ == "__main__":
    main()

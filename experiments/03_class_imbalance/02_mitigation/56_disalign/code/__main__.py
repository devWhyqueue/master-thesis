"""Command-line entry point for exp-56 (revised DisAlign on BRACS and TCGA-UT)."""

from __future__ import annotations

import argparse
import logging

import _bootstrap  # noqa: F401
import torch

from centre import N_DRAWS, N_SPLITS

from disalign_revision import load_study_config
from disalign_revision.analyze import run_analyze, write_tables
from disalign_revision.calibrators import fit_split
from disalign_revision.records import check_reproduction, write_records
from disalign_revision.selection import lock_selection

__all__ = ["main"]

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="study config (repeat for reproduce, record and analyze)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("lock", help="lock the validation-selected strengths")
    fit = commands.add_parser("fit", help="fit one split's missing calibrators")
    fit.add_argument("--split", type=int, required=True, choices=range(N_SPLITS))
    fit.add_argument("--draws", type=int, nargs="+", choices=range(N_DRAWS))
    commands.add_parser("reproduce", help="validation reproduction gate over all fits")
    commands.add_parser("record", help="run records with test logits, after the gate")
    commands.add_parser("analyze", help="paired bootstrap, checks and tables")
    commands.add_parser("tables", help="render the tables from the stored analysis")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Dispatch one subcommand; a failed reproduction exits non-zero."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(2)
    configs = [load_study_config(path) for path in args.config]
    if args.command == "lock":
        for config in configs:
            logger.info("selection locked in %s", lock_selection(config))
    elif args.command == "fit":
        draws = range(N_DRAWS) if args.draws is None else args.draws
        for config in configs:
            logger.info("%d new fits", fit_split(config, args.split, draws))
    elif args.command == "reproduce":
        result = check_reproduction(configs)
        logger.info("reproduction: %s", result)
        if not result["passed"]:
            raise SystemExit(1)
    elif args.command == "record":
        logger.info("%d new records", write_records(configs))
    elif args.command == "tables":
        logger.info("tables: %s", write_tables())
    else:
        logger.info("analysis: %s", run_analyze(configs))


if __name__ == "__main__":
    main()

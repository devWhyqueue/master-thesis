"""Command-line entry point for exp-60 (effective dimension of the readout)."""

from __future__ import annotations

import argparse
import logging

import _bootstrap  # noqa: F401

from centre import N_DRAWS, N_SPLITS

from dimension import load_study_config
from dimension.analyze import run_analyze
from dimension.fit import fit_shard
from dimension.report import render

__all__ = ["main"]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="required by fit and analyze")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="every fit of one (split, draw)")
    fit.add_argument(
        "--task",
        type=int,
        required=True,
        choices=range(N_SPLITS * N_DRAWS),
        help="split * 10 + draw",
    )
    commands.add_parser("analyze", help="gates, paired bootstrap and rules")
    commands.add_parser("render", help="figures and tables from both analyses")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Fit one shard or analyze one dataset."""
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.command == "render":
        logging.info("tables: %s", render())
        return
    if args.config is None:
        parser.error("--config is required")
    config = load_study_config(args.config)
    if args.command == "fit":
        fit_shard(config, *divmod(args.task, N_DRAWS))
    else:
        logging.info("analysis: %s", run_analyze(config))


if __name__ == "__main__":
    main()

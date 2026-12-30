"""Command-line entry point for exp-60 (effective dimension of the readout)."""

from __future__ import annotations

import argparse
import logging

import _bootstrap  # noqa: F401

from centre import N_DRAWS, N_SPLITS

from dimension import load_study_config
from dimension.analyze import run_analyze
from dimension.fit import fit_shard

__all__ = ["main"]


def main(argv: list[str] | None = None) -> None:
    """Fit one shard or analyze one dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    config = load_study_config(args.config)
    if args.command == "fit":
        fit_shard(config, *divmod(args.task, N_DRAWS))
    else:
        logging.info("analysis: %s", run_analyze(config))


if __name__ == "__main__":
    main()

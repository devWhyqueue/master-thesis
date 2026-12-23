"""Collect the update-budget runs and apply the refit rule to paired validation gains."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

KEYS = ["method", "dataset", "split", "draw"]
GROUP = ["method", "dataset", "factor"]
FACTORS = {"cuda": (2, 4), "ce": (2, 4), "gcl": (2, 4, 16)}
SHARDS = {
    ("cuda", "bracs"): 15,
    ("ce", "bracs"): 15,
    ("gcl", "bracs"): 6,
    ("cuda", "tcga_ut"): 6,
    ("ce", "tcga_ut"): 6,
    ("gcl", "tcga_ut"): 6,
}
LOGGER = logging.getLogger(__name__)


def collect(output: Path) -> pd.DataFrame:
    """One row per method, shard, update factor and point of the training curve."""
    rows = []
    for path in sorted(output.glob("cuda-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        where = {k: run[k] for k in ("dataset", "split", "draw", "factor")}
        for method in ("cuda", "ce"):
            for i, point in enumerate(run[method], start=1):
                fraction = i / len(run[method])
                rows.append({"method": method, **where, "fraction": fraction, **point})
    for path in sorted(output.glob("gcl-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        where = {k: run[k] for k in ("dataset", "split", "draw")}
        for factor, point in run["scores"].items():
            place = {**where, "factor": int(factor), "fraction": 1.0}
            rows.append({"method": "gcl", **place, **point})
    return pd.DataFrame(rows)


def gains(frame: pd.DataFrame) -> pd.DataFrame:
    """Paired final validation gain over the original budget and the pre-set refit rule."""
    final = frame.loc[frame["fraction"] == 1.0, [*KEYS, "factor", "validation"]]
    base = final.loc[final["factor"] == 1, [*KEYS, "validation"]]
    pairs = final.loc[final["factor"] > 1].merge(
        base, on=KEYS, suffixes=("", "_base"), validate="many_to_one"
    )
    pairs["gain"] = pairs["validation"] - pairs["validation_base"]
    rows = []
    for (method, dataset, factor), group in pairs.groupby(GROUP):
        gain = group["gain"]
        positive = int((group.groupby("split")["gain"].mean() > 0).sum())
        rows.append(
            {
                **{"method": method, "dataset": dataset, "factor": factor},
                **{"shards": len(gain), "mean": gain.mean(), "std": gain.std()},
                **{"min": gain.min(), "max": gain.max(), "positive_splits": positive},
                "refit": bool(gain.mean() >= 1 and positive >= 2),
            }
        )
    return pd.DataFrame(rows)


def _check(table: pd.DataFrame) -> None:
    expected = {(*key, f) for key in SHARDS for f in FACTORS[key[0]]}
    found = set()
    for row in table.to_dict("records"):
        key = row["method"], row["dataset"]
        if row["shards"] != SHARDS[key]:
            raise ValueError(f"Incomplete comparison: {row}")
        found.add((*key, row["factor"]))
    if found != expected:
        raise ValueError(f"Missing comparisons: {expected - found}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory with the run records")
    args = parser.parse_args()
    points = collect(args.output)
    summary = gains(points)
    _check(summary)
    points.to_csv(Path(__file__).with_name("updates.csv"), index=False)
    levels = points[points["fraction"] == 1.0].groupby(GROUP)
    LOGGER.info("%s", levels[["train_loss", "validation"]].mean().round(3).to_string())
    LOGGER.info("%s", summary.round(3).to_string())

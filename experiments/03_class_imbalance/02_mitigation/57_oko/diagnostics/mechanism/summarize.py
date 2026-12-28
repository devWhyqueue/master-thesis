"""Paired bootstrap of the mechanism controls and pooled patch influence; writes ``summary.json``."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import numpy as np
from imbalance_benchmark.common import write_json

from analyze.paths import shard_keys

from efficient_lora.report.confirm import _distributions

from gcl_bracs.analyze import Dirs, alignment
from gcl_bracs.records import read_json

from intended import ARMS, lr_paths
from intended.analyze import _interval, _selected_dirs, share_summary, summarize
from intended.fit_lr import LAMBDA_NAME

from oko_readout import METHOD, load_study_config
from oko_readout.analyze import EXP49_ANALYSIS, _study_dirs, check_references
from run import RIDGE, SAME, mechanism_config

HERE = Path(__file__).resolve().parent


def _dirs(path: str) -> Dirs:
    stored, config = load_study_config(path), mechanism_config(path)
    dirs = _study_dirs(stored)
    methods = {SAME: config["oko"]["odd_counts"], RIDGE: [None]}
    grid = {"mitigation": {"grid": {arm: {"lr": methods} for arm in ARMS}}}
    specs = {
        f"{method}:{arm}": (grid, lr_paths(config), arm, "lr", method)
        for method in methods
        for arm in ARMS
    }
    return {**dirs, **_selected_dirs(specs)[1]}


def ratio_summary(top: np.ndarray, bottom: np.ndarray) -> dict[str, float]:
    """Ratio of two paired effects with its 95 % interval."""
    return _interval(top / bottom)


def contrasts(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    """Every paired contrast named in the README, at ratio 100 and on balanced data."""
    result: dict[str, Any] = {}
    for arm, reference in (("r100", "bs:r100"), ("r1", "ce:r1")):
        base, oko = dists[reference], dists[f"{METHOD}:{arm}"]
        for method in (METHOD, SAME, RIDGE):
            result[f"{method}_minus_bs:{arm}"] = summarize(
                dists[f"{method}:{arm}"] - base
            )
        for method in (SAME, RIDGE):
            own = dists[f"{method}:{arm}"]
            result[f"{METHOD}_minus_{method}:{arm}"] = summarize(oko - own)
            result[f"{method}_share:{arm}"] = ratio_summary(own - base, oko - base)
    return result


def recovery(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    """Gain over plain CE at ratio 100, in points and as a share of the imbalance damage."""
    ce = dists["ce:r100"]
    damage = dists["ce:r1"] - ce
    gains = {m: dists[f"{m}:r100"] - ce for m in ("bs", SAME, METHOD, RIDGE)}
    return {
        method: {"R": summarize(gain), "share": share_summary(gain / damage)}
        for method, gain in gains.items()
    }


def influence_summary(root: dict[int, dict[str, Path]]) -> dict[str, Any]:
    """Class-averaged influence curves and effective patch shares, by class-frequency third."""
    shards = [
        read_json(root[s]["results"] / "influence" / f"draw_{d}.json")
        for s, d in shard_keys()
    ]
    result: dict[str, Any] = {}
    for label in ("bs", METHOD):
        curves, effective = [], []
        for shard in shards:
            order = np.argsort(-np.asarray(shard["counts"]), kind="stable")
            rows = [shard[label]["classes"][index] for index in order]
            thirds = np.array_split(np.arange(len(order)), 3)
            groups = [np.arange(len(order)), *thirds]
            curves.append([np.mean([rows[i]["curve"] for i in g], 0) for g in groups])
            effective.append(
                [np.mean([rows[i]["effective"] for i in g]) for g in groups]
            )
        result[label] = {
            "curve": dict(zip(GROUPS, np.mean(curves, 0).tolist())),
            "effective": dict(zip(GROUPS, np.mean(effective, 0).tolist())),
            "effective_by_shard": [float(row[0]) for row in effective],
            "agreement_min": min(shard[label]["agreement"] for shard in shards),
            "unconverged": sum(not shard[label]["converged"] for shard in shards),
        }
    return result


GROUPS = ("all", "head", "middle", "tail")


def _choices(dirs: Dirs, label: str) -> dict[str, Any]:
    rows = [read_json(path / LAMBDA_NAME) for path in dirs[label].values()]
    names = [path.parent.name for path in dirs[label].values()]
    return {
        "lambda": dict(Counter(f"{row['selected_lambda']:g}" for row in rows)),
        "param": dict(Counter(names)),
        "unconverged": sum(row["converged"].count(False) for row in rows),
    }


def main() -> None:
    """Summarize one dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    path = parser.parse_args().config
    config, dirs = load_study_config(path), _dirs(path)
    aligned = alignment(dirs)
    dists, extra = _distributions(config, dirs)
    name = config["dataset"]["name"]
    published = read_json(EXP49_ANALYSIS)["datasets"][name]
    summary = {
        "exp49_reproduced": check_references(dists, published),
        "alignment": aligned,
        "ba": {label: _interval(value) for label, value in dists.items()},
        "recovery": recovery(dists),
        "contrasts": contrasts(dists),
        "thirds": extra["thirds"],
        "influence": influence_summary(lr_paths(mechanism_config(path))),
        "choices": {
            f"{method}:{arm}": _choices(dirs, f"{method}:{arm}")
            for method in (SAME, RIDGE)
            for arm in ARMS
        },
    }
    out = Path(mechanism_config(path)["paths"]["outputs"])
    write_json((HERE.parents[5] / out) / "summary.json", summary)


if __name__ == "__main__":
    main()

"""Collect paired validation scores and exposure summaries from the CUDA screen."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from controls import RATES
from curriculum import Trial, select_rate, trials
from prevalence.fit import class_permutation
from refit import PROBABILITIES, ROUNDS
from breadth import LAMBDAS


def _controls(record: dict) -> list[dict]:
    rows = []
    for rate in RATES:
        for method in ("ce", "bs"):
            value = record["scores"][str(rate)][method]
            rows.append(dict(method=method, rate=rate, ba=value))
    refs = record["references"]
    for key, method in [
        ("0_ce_None", "exp49_ce"),
        ("1_ce_None", "lr_ce"),
        ("1_bs_1.0", "lr_bs"),
    ]:
        rows.append(dict(method=method, ba=refs[key]))
    for p in (0.25, 0.5, 1.0):
        rows.append(
            dict(
                method="exp45_cuda",
                probability=p,
                rate=RATES[0],
                ba=refs[f"2_cuda_{p}"],
            )
        )
    return rows


def _exposure(levels: np.ndarray, split: int) -> dict:
    k = levels.shape[1]
    order = class_permutation(split, 0, k)
    return {
        label: float(levels[:, group].mean())
        for label, group in zip(
            ("head", "middle", "tail"), np.array_split(order, 3), strict=True
        )
    }


def _trajectory(folder: Path, dataset: str, split: int, trial: Trial) -> dict:
    record = json.loads((folder / f"{dataset}-{split}-{trial.name}.json").read_text())
    if (record["dataset"], record["split"], record["trial"]) != (
        dataset,
        split,
        trial._asdict(),
    ):
        raise ValueError(f"Trial mismatch in {dataset} split {split} {trial.name}")
    levels = np.asarray(record["levels"])
    steps, interval, k = (600, 13, 7) if dataset == "bracs" else (2400, 127, 30)
    expected = steps // interval if trial.original_timing else -(-steps // interval)
    if levels.shape != (expected, k) or levels.min() < 0 or levels.max() > 10:
        raise ValueError("Invalid curriculum history")
    if record["seen"] != steps * 256 or not 0 < record["augmented"] <= record["seen"]:
        raise ValueError("Invalid exposure")
    return dict(
        method=trial.name,
        rate=trial.rate,
        probability=trial.probability,
        gamma=trial.gamma,
        magnitude=10 / trial.scale,
        ba=record["ba"],
        augmented=record["augmented"] / record["seen"],
        **_exposure(levels, split),
    )


def _replay(folder: Path, split: int, trial: Trial) -> dict:
    prefix = "replay" if split == 0 else f"replay-{split}"
    record = json.loads((folder / f"{prefix}-{trial.name}.json").read_text())
    if (
        record["trial"] != trial._asdict()
        or "H100" not in record["gpu"]
        or record["seen"] != 600 * 256
    ):
        raise ValueError("Unexpected BRACS replay")
    levels = np.asarray(record["levels"])
    if levels.shape != (46 if trial.original_timing else 47, 7):
        raise ValueError("Incomplete BRACS replay")
    return dict(
        method=f"replay_{trial.name}",
        rate=trial.rate,
        probability=trial.probability,
        gamma=trial.gamma,
        magnitude=10 / trial.scale,
        ba=record["ba"],
        **_exposure(levels, split),
    )


def collect(folder: Path, dataset: str) -> list[dict]:
    """Require all three matched splits and the planned trajectories."""
    records = [
        json.loads((folder / f"{dataset}-{s}.json").read_text()) for s in range(3)
    ]
    rate = select_rate(records)
    grid = trials(dataset, rate)
    if rate == RATES[0]:
        grid = grid[:-1]
    rows = []
    for split, record in enumerate(records):
        if (record["dataset"], record["split"]) != (dataset, split) or abs(
            record["delta"]
        ) > 0.25:
            raise ValueError("CE reproduction or allocation failed")
        items = _controls(record) + [
            _trajectory(folder, dataset, split, t) for t in grid
        ]
        if dataset == "bracs":
            items.extend(_replay(folder, split, grid[i]) for i in (0, 1, 5))
        for item in items:
            if not 0 <= item["ba"] <= 100:
                raise ValueError("Invalid balanced accuracy")
            rows.append(dict(dataset=dataset, split=split, **item))
    return rows


def _check_refit(record: dict) -> None:
    refs = record["refs"]
    steps = record["rounds"]
    if abs(record["initial"]["ba"] - refs["ce"]) > 0.1:
        raise ValueError("CE mismatch")
    if [r["step"] for r in steps] != list(range(1, ROUNDS + 1)):
        raise ValueError("Incomplete trajectory")
    if tuple(r["penalty"] for r in record["path"]) != LAMBDAS:
        raise ValueError("Incomplete final regularization grid")
    if any(
        r["penalty"] != refs["penalty"] or not 0 <= r["replaced"] <= record["n"]
        for r in steps
    ):
        raise ValueError("Unexpected trajectory parameter or count")
    if any(
        not 0 <= r["ba"] <= 100 or not 0 <= r["gradient"] <= 1e-5
        for r in [record["initial"], *steps, *record["path"]]
    ):
        raise ValueError("Invalid fit")


def _refit_rows(folder: Path, dataset: str, split: int, p: float) -> list[dict]:
    record = json.loads((folder / f"{dataset}-{split}-{p}.json").read_text())
    if (record["dataset"], record["split"], record["probability"]) != (
        dataset,
        split,
        p,
    ):
        raise ValueError("Unexpected refit identity")
    _check_refit(record)
    refs = record["refs"]
    meta = dict(
        dataset=dataset,
        split=split,
        probability=p,
        ce_r1=refs["balanced"],
        ce_r100=refs["ce"],
        bs=refs["bs"],
    )
    rows = [dict(**meta, phase="initial", step=0, **record["initial"])]
    for step in record["rounds"]:
        values = step.copy()
        levels = np.array([values.pop("levels")])
        rows.append(
            dict(**meta, phase="curriculum", **values, **_exposure(levels, split))
        )
    rows.extend(
        dict(**meta, phase="final_grid", step=ROUNDS, **r) for r in record["path"]
    )
    return rows


def _write_refits(folder: Path) -> None:
    rows = [
        row
        for ds in ("bracs", "tcga_ut")
        for split in range(3)
        for p in PROBABILITIES
        for row in _refit_rows(folder, ds, split, p)
    ]
    with (
        Path(__file__)
        .with_name("refits.csv")
        .open("w", newline="", encoding="utf-8") as file
    ):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--refits", action="store_true")
    args = parser.parse_args()
    if args.refits:
        _write_refits(args.folder)
        raise SystemExit(0)
    records = [row for ds in ("bracs", "tcga_ut") for row in collect(args.folder, ds)]
    with (
        Path(__file__)
        .with_name("validation.csv")
        .open("w", newline="", encoding="utf-8") as file
    ):
        fields = [
            "dataset",
            "split",
            "method",
            "rate",
            "probability",
            "gamma",
            "magnitude",
            "ba",
            "augmented",
            "head",
            "middle",
            "tail",
        ]
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

"""Check the matched gamma grids and summarize validation BA across split-draw pairs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["dataset", "split", "draw"]
GAMMAS = (0.5, 1.0, 1.5, 2.0)
DATASETS = ("bracs", "tcga_ut")
METHODS = ("original", "adam", "lbfgs")
HERE = Path(__file__).resolve().parent


def _collect(directory: Path) -> pd.DataFrame:
    frames = []
    for dataset in DATASETS:
        for path in sorted(directory.glob(f"{dataset}-*-*.csv")):
            frames.append(pd.read_csv(path).assign(dataset=dataset))
    return pd.concat(frames, ignore_index=True)


def _check(data: pd.DataFrame) -> None:
    grid = pd.MultiIndex.from_product([DATASETS, range(3), range(10), GAMMAS])
    if not data.set_index([*KEYS, "gamma"]).index.sort_values().equals(grid):
        raise ValueError("Unvollständiges oder doppeltes Gitter")
    if not np.isfinite(data.select_dtypes("number").to_numpy()).all():
        raise ValueError("Ungültige Messwerte")
    counts = data.groupby(KEYS)[["ce", "bs", "penalty"]].nunique()
    if np.any(np.asarray(counts) != 1):
        raise ValueError("Unterschiedliche Referenzmodelle")
    if (data.loss > data.initial_loss + 1e-12).any():
        raise ValueError("Anstieg des Trainingsverlusts")
    if not np.array_equal(data["converged"], data["gradient"] <= 1e-8):
        raise ValueError("Konvergenzstatus stimmt nicht mit dem Gradienten überein")


def select(data: pd.DataFrame) -> pd.DataFrame:
    """Choose gamma separately for each fixed method, breaking ties toward lower gamma."""
    ordered = data.sort_values("gamma").reset_index(drop=True)
    scores = ordered.groupby(KEYS)[["ce", "bs", "penalty"]].first()
    for method in METHODS:
        winners = ordered.groupby(KEYS)[method].idxmax()
        selected = ordered.loc[winners].set_index(KEYS)
        scores[method] = selected[method]
        scores[f"{method}_gamma"] = selected.gamma
    valid = ordered[ordered["converged"]].groupby(KEYS)["lbfgs"].max()
    scores["converged_only"] = valid
    scores["winner_converged"] = scores.lbfgs.eq(valid.reindex(scores.index))
    scores["lbfgs_minus_adam"] = scores.lbfgs - scores.adam
    scores["lbfgs_minus_original"] = scores.lbfgs - scores.original
    return scores.reset_index()


def gamma_grid(baseline: pd.DataFrame, extension: pd.DataFrame) -> pd.DataFrame:
    """Align the replay at gamma 2 and return one column per AdamW strength."""
    _check(baseline)
    reference = baseline.pivot(index=KEYS, columns="gamma", values="adam")
    common = extension.loc[extension.gamma <= 4]
    extra = common.pivot(index=KEYS, columns="gamma", values="adam")
    if not extra.index.equals(reference.index) or list(extra.columns) != [2, 2.5, 3, 4]:
        raise ValueError("Unvollständige Erweiterung")
    if not np.isfinite(extra.to_numpy()).all() or extension.gamma.isna().any():
        raise ValueError("Ungültige Validierungswerte")
    np.testing.assert_allclose(extra[2], reference[2], rtol=0, atol=1e-8)
    upper = extension.loc[extension.gamma > 4].pivot(
        index=KEYS, columns="gamma", values="adam"
    )
    if not upper.index.equals(reference.loc[["bracs"]].index) or list(
        upper.columns
    ) != [5, 6, 8]:
        raise ValueError("Unvollständige BRACS-Erweiterung")
    if not np.isfinite(upper.to_numpy()).all():
        raise ValueError("Ungültige BRACS-Werte")
    return reference.join(extra.drop(columns=2)).join(upper)


def _report_grid(directory: Path | None) -> None:
    path = HERE / "gamma.csv"
    extension = _collect(directory) if directory else pd.read_csv(path)
    grid = gamma_grid(pd.read_csv(HERE / "validation.csv"), extension)
    if directory:
        extension.sort_values([*KEYS, "gamma"]).to_csv(path, index=False)
    prior = grid.loc[:, list(GAMMAS)].max(axis=1)
    gain = grid.max(axis=1) - prior
    winners = grid.idxmax(axis=1)
    logging.info("\n%s", grid.groupby(level="dataset").mean().to_string())
    logging.info("\n%s", winners.groupby(level="dataset").value_counts())
    logging.info("\n%s", gain.groupby(level="dataset").agg(["mean", "max"]))
    logging.info("\n%s", gain.groupby(level=["dataset", "split"]).mean())


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.grid:
        _report_grid(args.collect)
        return
    path = HERE / "validation.csv"
    data = _collect(args.collect) if args.collect else pd.read_csv(path)
    _check(data)
    if args.collect:
        data.sort_values([*KEYS, "gamma"]).to_csv(path, index=False)
    scores = select(data)
    columns = ["ce", "bs", *METHODS, "lbfgs_minus_adam", "lbfgs_minus_original"]
    for keys in [["dataset"], ["dataset", "split"]]:
        logging.info("\n%s", scores.groupby(keys)[columns].mean().to_string())
    logging.info("\n%s", data.groupby(["dataset", "converged"]).size())
    valid = scores.dropna(subset=["converged_only"])
    comparison = ["original", "adam", "converged_only"]
    logging.info("\n%s", valid.groupby("dataset")[comparison].agg(["mean", "count"]))
    logging.info("\n%s", scores.groupby("dataset").winner_converged.sum())
    logging.info("\n%s", scores.groupby("dataset").lbfgs_minus_adam.agg(["min", "max"]))


if __name__ == "__main__":
    _main()

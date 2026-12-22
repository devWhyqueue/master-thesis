"""Compare fixed optimizers on exp-49 r100 validation using the saved CE path."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
from decodability.linear import LinearFitResult
from imbalance_benchmark.analysis.reporting.clustered_endpoints import (
    _macro_recall_mean,
)

from analyze.paths import run_dir
from analyze.select import _validation_ba
from breadth import LAMBDAS, exp2_split_paths
from breadth.fit import EvalPartition
from breadth.sampling import load_features_for_df
from calibration import Batch, class_weights, fit
from intended import load_protocol_config, lr_paths
from intended.fit_lr import ArmData, PATH_NAME, _arm, disalign_logits
from intended.lam import load_path, logits
from lora_ablation import init_seed
from prevalence import patients_per_class
from prevalence.fit import _shard_context

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Split:
    """Manifest-order train and validation rows for one split."""

    config: dict
    index: int
    names: list[str]
    train: pd.DataFrame
    validation: EvalPartition

    def score(self, scores: np.ndarray) -> float:
        """Patient-macro balanced accuracy in percent."""
        patients = self.validation.val_id["case_id"].astype(str).to_numpy()
        return 100 * _macro_recall_mean(
            self.validation.val_y, scores.argmax(1), patients
        )


def _split(dataset: str, index: int) -> Split:
    config = load_protocol_config(f"configs/{dataset}.yaml")
    root = exp2_split_paths(config, index)["data"]
    names = json.loads((root / "manifest_freeze.json").read_text())["class_names"]
    manifest = pd.read_csv(root / "manifest.csv")
    train = manifest.query("split == 'train'").reset_index(drop=True)
    val = manifest.query("split == 'validation'").reset_index(drop=True)
    x = load_features_for_df(val)
    y = val.cancer_type.map(dict(zip(names, range(len(names))))).to_numpy(
        dtype=np.int64
    )
    validation = EvalPartition(x, y, val, x[:0], y[:0], val.iloc[:0])
    return Split(config, index, names, train, validation)


class Draw(NamedTuple):
    """A fixed CE readout with its training rows and reference scores."""

    arm: ArmData
    head: LinearFitResult
    references: dict
    seed: int


def _draw(split: Split, index: int) -> Draw:
    quota = patients_per_class(split.config)
    arm = _arm(
        _shard_context(split.train, split.names, split.index, index, quota), "r100"
    )
    paths = lr_paths(split.config)[split.index]
    directory = run_dir(paths, "r100", "ce", None, index)
    counts = json.loads((directory / "run.json").read_text())["class_counts"]
    np.testing.assert_array_equal(arm.counts, [counts[name] for name in split.names])
    selection = json.loads((directory / "lambda.json").read_text())
    position = selection["selected_index"]
    head = load_path(directory / PATH_NAME)[position]
    if not head.converged or LAMBDAS[position] != selection["selected_lambda"]:
        raise ValueError("Ungültiges CE-Modell")
    ce = 100 * _validation_ba(directory)
    np.testing.assert_allclose(
        split.score(logits(head, split.validation.val_x)), ce, atol=1e-8, rtol=0
    )
    bs = 100 * _validation_ba(run_dir(paths, "r100", "bs", 1.0, index))
    refs = dict(split=split.index, draw=index, penalty=LAMBDAS[position], ce=ce, bs=bs)
    return Draw(arm, head, refs, init_seed(split.index, index))


def _adam(split: Split, draw: Draw, gamma: float, rate: float) -> float:
    config = {
        "mitigation": {
            "train": {
                "stage2": {**split.config["mitigation"]["train"]["stage2"], "lr": rate}
            }
        }
    }
    validation, _ = disalign_logits(
        config, draw.arm, split.validation, draw.head, gamma, draw.seed
    )
    return split.score(validation)


def _features(x: np.ndarray, head: LinearFitResult, device: torch.device) -> tuple:
    features = torch.as_tensor(x, dtype=torch.float64, device=device)
    weight = torch.as_tensor(head.coef, device=device)
    bias = torch.as_tensor(head.intercept, device=device)
    return features, features @ weight.T + bias


def _calibrate(
    batch: Batch, val: torch.Tensor, scores: torch.Tensor, split: Split
) -> dict:
    model, stats = fit(batch)
    with torch.no_grad():
        calibrated = model(val, scores)
        if not torch.isfinite(calibrated).all():
            raise ValueError("Ungültige Logits")
        return dict(lbfgs=split.score(calibrated.cpu().numpy()), **stats)


def _compare(split: Split, draw: Draw, device: torch.device) -> list[dict]:
    config = split.config
    paths = lr_paths(config)[split.index]
    x, train = _features(draw.arm.x, draw.head, device)
    val, scores = _features(split.validation.val_x, draw.head, device)
    labels = torch.as_tensor(draw.arm.y, device=device)
    rows = []
    for gamma in config["mitigation"]["grid"]["r100"]["lr"]["disalign"]:
        directory = run_dir(paths, "r100", "disalign", gamma, draw.references["draw"])
        original = 100 * _validation_ba(directory)
        if gamma == 1:
            np.testing.assert_allclose(
                _adam(split, draw, gamma, 0.001), original, atol=1e-8, rtol=0
            )
        adam = _adam(split, draw, gamma, 0.01)
        weights = class_weights(draw.arm.counts, gamma, device)
        stats = _calibrate(Batch(x, train, labels, weights), val, scores, split)
        refs = dict(**draw.references, gamma=gamma, original=original, adam=adam)
        rows.append({**refs, **stats})
        LOGGER.info("%s", rows[-1])
    return rows


def _extend(
    split: Split, draw: Draw, baseline: pd.DataFrame, upper: bool
) -> list[dict]:
    scores = []
    saved = baseline.loc[(split.index, draw.references["draw"])]
    np.testing.assert_equal(saved["penalty"], draw.references["penalty"])
    strengths = (5.0, 6.0, 8.0) if upper else (2.0, 2.5, 3.0, 4.0)
    for gamma in strengths:
        adam = _adam(split, draw, gamma, 0.01)
        if gamma == 2:
            np.testing.assert_allclose(adam, saved["adam"], atol=1e-8, rtol=0)
        scores.append(dict(**draw.references, gamma=gamma, adam=adam))
    return scores


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("dataset", choices=["bracs", "tcga_ut"])
    parser.add_argument("split", type=int)
    parser.add_argument("draws", nargs="+", type=int)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--upper", action="store_true")
    args = parser.parse_args()
    if args.upper and (args.dataset != "bracs" or not args.extend):
        parser.error("--upper erfordert bracs und --extend")
    return args


def _main() -> None:
    args = _arguments()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = _split(args.dataset, args.split)
    output = args.output
    baseline = None
    if args.extend:
        saved = pd.read_csv(output / "validation.csv")
        subset = saved[(saved.dataset == args.dataset) & (saved.gamma == 2)]
        baseline = subset.set_index(["split", "draw"]).sort_index()
        output = output / "grid"
        output.mkdir(exist_ok=True)
    prefix = "bracs-upper" if args.upper else args.dataset
    for index in args.draws:
        path = output / f"{prefix}-{args.split}-{index}.csv"
        if path.exists():
            continue
        draw = _draw(split, index)
        rows = (
            _extend(split, draw, baseline, args.upper)
            if baseline is not None
            else _compare(split, draw, device)
        )
        pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    _main()

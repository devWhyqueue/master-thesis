"""Describe the fitted heads of one (split, draw) at ratio 100: signal, noise and noisy directions."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import numpy as np
import torch
from imbalance_benchmark.common import write_json

from analyze.paths import run_dir
from analyze.select import _validation_ba

from gcl_bracs.records import read_json

from intended import lr_paths
from intended.fit_lr import LAMBDA_NAME, PATH_NAME
from intended.lam import load_path

from oko_readout import METHOD, intended_config, load_study_config
from oko_readout.candidate import load_arm, load_shard
from run import RIDGE, SAME, _tensor, mechanism_config

SPECTRUM_BINS = 20


def class_moments(
    x: torch.Tensor, y: torch.Tensor, n_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Class means and the within-class covariance, every class counting equally."""
    means = torch.stack([x[y == c].mean(0) for c in range(n_classes)])
    within = x.new_zeros(x.shape[1], x.shape[1])
    for c in range(n_classes):
        centred = x[y == c] - means[c]
        within += centred.T @ centred / len(centred) / n_classes
    return means, within


def signal_and_noise(
    coef: torch.Tensor, means: torch.Tensor, within: torch.Tensor
) -> dict[str, float]:
    """Variance of the class scores between classes and within classes (constant scores removed)."""
    direction = coef - coef.mean(0)
    direction = direction / direction.norm()
    signal = (means - means.mean(0)) @ direction.T
    noise = torch.einsum("ij,jk,ik->", direction, within, direction)
    between = float(signal.square().sum() / len(means))
    return {"signal": between, "noise": float(noise), "ratio": between / float(noise)}


def recall(
    coef: torch.Tensor, bias: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> float:
    """Mean per-class recall over patches, in percent."""
    hit = (x @ coef.T + bias).argmax(1) == y
    return 100 * float(
        torch.stack([hit[y == c].double().mean() for c in y.unique()]).mean()
    )


def describe(
    head: Mapping[str, np.ndarray],
    train: tuple[torch.Tensor, ...],
    test: tuple[torch.Tensor, ...],
) -> dict[str, float | list[float]]:
    """All measures of one head; the spectrum runs from the noisiest feature direction down."""
    x, y, basis = train
    coef = torch.as_tensor(head["coef"], device=x.device)
    bias = torch.as_tensor(head["intercept"], device=x.device)
    direction = coef - coef.mean(0)
    energy = (direction @ basis.flip(1)).square().sum(0)
    bins = torch.stack([part.sum() for part in energy.tensor_split(SPECTRUM_BINS)])
    return {
        "train_recall": recall(coef, bias, x, y),
        "test_recall": recall(coef, bias, test[0], test[1]),
        **signal_and_noise(coef, test[2], test[3]),
        "spectrum": (bins / bins.sum()).tolist(),
    }


def _plain_ce(config: dict[str, Any], split: int, draw: int) -> dict[str, np.ndarray]:
    """exp-49's stored plain cross-entropy head at ratio 100."""
    paths = lr_paths(intended_config(config))[split]
    source = run_dir(paths, "r100", "ce", None, draw)
    index = read_json(source / LAMBDA_NAME)["selected_index"]
    fit = load_path(source / PATH_NAME)[index]
    return {"coef": fit.coef, "intercept": fit.intercept}


def _describe_shard(path: str, split: int, draw: int) -> dict[str, Any]:
    config = mechanism_config(path)
    ctx, shard = load_shard(config, split, draw)
    arm, paths = load_arm(ctx, shard, "r100"), lr_paths(config)[split]
    n_classes = len(arm.counts)
    x, y = _tensor(arm.x), _tensor(arm.y)
    basis = torch.linalg.eigh(class_moments(x, y, n_classes)[1])[1]
    test_x = _tensor(np.asarray(ctx.evals.test_x, np.float64))
    test_y = _tensor(np.asarray(ctx.evals.test_y, np.int64))
    test = (test_x, test_y, *class_moments(test_x, test_y, n_classes))
    best = max(
        config["oko"]["odd_counts"],
        key=lambda k: _validation_ba(run_dir(paths, "r100", SAME, k, draw)),
    )
    names = {"bs": "bs", METHOD: METHOD, SAME: f"{SAME}{best}", RIDGE: RIDGE}
    ce = _plain_ce(load_study_config(path), split, draw)
    found = {"ce": describe(ce, (x, y, basis), test)}
    for label, name in names.items():
        source = Path(paths["results"]) / "heads" / f"r100_{name}_{draw}.npz"
        with np.load(source) as head:
            found[label] = describe(head, (x, y, basis), test)
    return found


def main() -> None:
    """Write one shard's description next to its influence file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", type=int, required=True, help="split * 10 + draw")
    args = parser.parse_args()
    split, draw = divmod(args.task, 10)
    root = Path(lr_paths(mechanism_config(args.config))[split]["results"]) / "geometry"
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / f"draw_{draw}.json", _describe_shard(args.config, split, draw))


if __name__ == "__main__":
    main()

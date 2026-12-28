"""Fit the controls of one (split, draw) and measure patch influence. Rules: README.md."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import numpy as np
import torch
from decodability.linear import LinearFitResult
from imbalance_benchmark.common import RUN_RECORD_NAME, read_run_record, write_json

from analyze.paths import run_dir

from breadth import LAMBDAS

from gcl_bracs.records import read_json

from intended import ARMS, lr_paths
from intended.analyze import _selected_dirs, _specs
from intended.fit_lr import LAMBDA_NAME, ArmData, _Context, _record, balanced_weights
from intended.lam import logits, select_lambda, validation_scores

from lora_ablation import init_seed

from oko_readout import METHOD, intended_config, load_study_config
from oko_readout.candidate import load_arm, load_shard
from oko_readout.screen import load_lock
from oko_readout.sets import draw_sets, set_means, to_example_head
from solvers import concentration, logistic_path, patch_influence, ridge_path

LOGGER = logging.getLogger(__name__)
SAME, RIDGE = "same", "ridge"
SAME_LAMBDAS = [lam for lam in LAMBDAS if lam >= 1e-4]
RIDGE_LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4]
MIN_AGREEMENT = 0.99


def mechanism_config(path: str) -> dict[str, Any]:
    """exp-57's config with this diagnostic's own output root."""
    config = load_study_config(path)
    root = Path(config["paths"]["outputs"])
    return {**config, "paths": {"outputs": str(root / "mechanism")}}


def _tensor(values: np.ndarray) -> torch.Tensor:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.from_numpy(np.asarray(values)).to(device)


def same_class_rows(
    y: np.ndarray, pairs: np.ndarray, rows: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """The same sets with every odd-class patch replaced by a random patch of the pair class."""
    swapped = rows.copy()
    for label in np.unique(pairs):
        chosen, pool = pairs == label, np.flatnonzero(y == label)
        swapped[chosen, 2:] = rng.choice(pool, (int(chosen.sum()), rows.shape[1] - 2))
    return swapped


def _save_head(ctx: _Context, arm: ArmData, label: str, fit: LinearFitResult) -> None:
    path = Path(ctx.paths["results"]) / "heads" / f"{arm.name}_{label}_{ctx.draw}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, coef=fit.coef, intercept=fit.intercept)


def _save(
    ctx: _Context,
    arm: ArmData,
    key: tuple[str, float | None],
    path: list[LinearFitResult],
) -> None:
    cases = ctx.evals.val_id["case_id"].astype(str).to_numpy()
    index = select_lambda(path, ctx.evals.val_x, ctx.evals.val_y, cases)
    selection = {
        "selected_index": index,
        "selected_lambda": path[index].lambda_val,
        "val_scores": validation_scores(path, ctx.evals.val_x, ctx.evals.val_y, cases),
        "converged": [fit.converged for fit in path],
    }
    _save_head(
        ctx, arm, key[0] if key[1] is None else f"{key[0]}{key[1]:g}", path[index]
    )
    pair = (logits(path[index], ctx.evals.val_x), logits(path[index], ctx.evals.test_x))
    _record(ctx, arm, key, pair, selection)


def _pending(ctx: _Context, arm: str, method: str, param: float | None) -> bool:
    out = run_dir(ctx.paths, arm, method, param, ctx.draw)
    return not (out / RUN_RECORD_NAME).is_file()


def _fit_controls(ctx: _Context, arm: ArmData, multiplier: int) -> None:
    shard = (ctx.split, ctx.draw)
    for k in ctx.config["oko"]["odd_counts"]:
        if not _pending(ctx, arm.name, SAME, k):
            continue
        pairs, rows = draw_sets(arm, k, multiplier, shard)
        rng = np.random.default_rng([init_seed(*shard), k, 1])
        x = _tensor(set_means(arm.x, same_class_rows(arm.y, pairs, rows, rng)))
        ones = torch.ones(len(x), dtype=x.dtype, device=x.device)
        path = logistic_path(x, _tensor(pairs), ones, SAME_LAMBDAS)
        _save(ctx, arm, (SAME, float(k)), [to_example_head(fit, k) for fit in path])
    if _pending(ctx, arm.name, RIDGE, None):
        weights = _tensor(balanced_weights(arm.y, arm.counts, 1.0))
        path = ridge_path(_tensor(arm.x), _tensor(arm.y), weights, RIDGE_LAMBDAS)
        _save(ctx, arm, (RIDGE, None), path)


def _residual(
    fit: LinearFitResult, x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    scores = x @ _tensor(fit.coef).T + _tensor(fit.intercept)
    targets = torch.nn.functional.one_hot(y, scores.shape[1])
    return weights[:, None] * (targets - scores.softmax(1))


def _refit(
    ctx: _Context, arm: ArmData, label: str, directory: Path, multiplier: int
) -> dict[str, Any]:
    """Refit a stored selected model, compare its test predictions, and measure patch influence."""
    chosen = read_json(directory / LAMBDA_NAME)
    if label == METHOD:
        k = chosen["k"]
        y, rows = draw_sets(arm, k, multiplier, (ctx.split, ctx.draw))
        x, weights = set_means(arm.x, rows), np.ones(len(y))
    else:
        k, rows, x, y = None, np.arange(len(arm.y))[:, None], arm.x, arm.y
        weights = balanced_weights(arm.y, arm.counts, float(label == "bs"))
    data = (_tensor(x), _tensor(y), _tensor(weights))
    lam = chosen["selected_lambda"]
    fit = logistic_path(*data, [lam])[0]
    head = fit if k is None else to_example_head(fit, k)
    _save_head(ctx, arm, label, head)
    record = read_run_record(directory, splits=("test",), array_fields=("preds",))
    if record is None:
        raise ValueError(f"missing record {directory}")
    preds = logits(head, ctx.evals.test_x).argmax(1)
    agreement = float(np.mean(preds == record["splits"]["test"]["preds"]))
    if agreement < MIN_AGREEMENT:
        raise ValueError(f"{directory}: refit agrees on only {agreement:.4f}")
    influence = patch_influence(_residual(fit, *data), _tensor(rows), len(arm.y))
    own = influence.cpu().numpy()[np.arange(len(arm.y)), arm.y]
    return {
        "k": k,
        "lambda": lam,
        "converged": fit.converged,
        "agreement": agreement,
        "classes": [
            concentration(own[arm.y == label_index])
            for label_index in range(len(arm.counts))
        ],
    }


def _write_influence(
    ctx: _Context, arm: ArmData, stored: dict[str, Any], multiplier: int
) -> None:
    grid = {arm.name: {"lr": {METHOD: stored["oko"]["odd_counts"]}}}
    exp49 = _specs(intended_config(stored))
    specs = {
        **{label: exp49[f"{label}:{arm.name}"] for label in ("ce", "bs")},
        METHOD: (
            {"mitigation": {"grid": grid}},
            lr_paths(stored),
            arm.name,
            "lr",
            METHOD,
        ),
    }
    path = Path(ctx.paths["results"]) / "influence" / f"draw_{ctx.draw}.json"
    found = read_json(path) if path.is_file() else {}
    for label, dirs in _selected_dirs(specs)[1].items():
        if label not in found:
            directory = dirs[(ctx.split, ctx.draw)]
            found[label] = _refit(ctx, arm, label, directory, multiplier)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {**found, "counts": arm.counts.tolist()})
    LOGGER.info("influence written to %s", path)


def main() -> None:
    """Run every pending part of one shard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", type=int, required=True, help="split * 10 + draw")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_default_dtype(torch.float64)
    config = mechanism_config(args.config)
    multiplier = load_lock(config)["multiplier"]
    ctx, shard = load_shard(config, *divmod(args.task, 10))
    arms = {name: load_arm(ctx, shard, name) for name in ARMS}
    _write_influence(ctx, arms["r100"], load_study_config(args.config), multiplier)
    for name, arm in arms.items():
        _fit_controls(ctx, arm, multiplier)
        LOGGER.info("%s controls done", name)


if __name__ == "__main__":
    main()

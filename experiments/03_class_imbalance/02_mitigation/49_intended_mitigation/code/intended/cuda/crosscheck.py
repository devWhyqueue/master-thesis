"""Independent check of CUDA's common-reference contrasts from the stored test predictions.

Recomputes patient-macro BA per run with its own grouping, compares it with the endpoint written
at fit time, and repeats the paired Bayesian bootstrap with its own code and seed: one Dirichlet
weight per test patient shared across splits, draws resampled within splits. Points must match
``analysis.json`` exactly; interval ends within Monte Carlo tolerance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json

import numpy as np
import pandas as pd
from imbalance_benchmark.common import read_run_record, write_json

from analyze.paths import Shard, shard_keys
from mitigation.data import eval_arm, load_shard

from intended import REPORT_DIR
from intended.analyze import _selected_dirs, _specs
from intended.cuda.analyze import cuda_dirs

__all__ = ["crosscheck_dataset", "run_crosscheck"]

REPLICATES = 4000
SEED = 20261221
TOLERANCE_PP = 0.25
TOLERANCE_SHARE = 0.03
LABELS = (
    "ce:r1",
    "ce:r100",
    "bs:r100",
    "cuda:r1",
    "cuda:r100",
    "sgd_cuda:r1",
    "sgd_cuda:r100",
)


def _units(labels: np.ndarray, preds: np.ndarray, cases: np.ndarray) -> pd.DataFrame:
    """Recall of every (patient, class) pair present in the test split."""
    frame = pd.DataFrame({"case": cases, "label": labels, "correct": labels == preds})
    return frame.groupby(["case", "label"], sort=True)["correct"].mean().reset_index()


def _ba(
    units: pd.DataFrame, weights: np.ndarray, position: dict[str, int]
) -> np.ndarray:
    """Weighted patient-macro BA (%) for every weight column."""
    w = weights[np.array([position[c] for c in units["case"]])]
    recall = units["correct"].to_numpy(dtype=np.float64)[:, None]
    per_class = [
        (w[mask] * recall[mask]).sum(0) / w[mask].sum(0)
        for mask in (units["label"].to_numpy() == c for c in np.unique(units["label"]))
    ]
    return 100.0 * np.mean(per_class, axis=0)


def _test_cases(config: dict[str, Any]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    shards = {s: load_shard(config, s) for s in range(3)}
    return {
        s: (
            shard.test_df["case_id"].astype(str).to_numpy(),
            eval_arm(shard.test_df, shard.classes)[1],
        )
        for s, shard in shards.items()
    }


def _run_ba(
    directory: Path,
    cases: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    position: dict,
) -> np.ndarray:
    record = read_run_record(
        directory, splits=("test",), array_fields=("labels", "preds")
    )
    if record is None:
        raise ValueError(f"missing run record at {directory}")
    test = record["splits"]["test"]
    if not np.array_equal(np.asarray(test["labels"]), labels):
        raise ValueError(f"{directory}: test labels not in manifest order")
    ba = _ba(_units(labels, np.asarray(test["preds"]), cases), weights, position)
    stored = 100.0 * float(test["endpoints"]["patient_macro_balanced_accuracy"])
    if abs(ba[0] - stored) > 1e-6:
        raise ValueError(f"{directory}: BA {ba[0]} differs from stored {stored}")
    return ba


def _pooled(
    per_shard: dict[Shard, np.ndarray], counts: dict[int, np.ndarray]
) -> np.ndarray:
    total = sum(counts[s][:, d] * per_shard[(s, d)] for s, d in shard_keys())
    return np.asarray(total / sum(counts[s].sum(1) for s in counts), dtype=np.float64)


def _resampling(
    cases: dict[int, tuple],
) -> tuple[np.ndarray, dict[str, int], dict[int, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    patients = sorted({c for s in cases for c in cases[s][0]})
    n = len(patients)
    weights = np.ones((n, REPLICATES + 1))
    weights[:, 1:] = n * rng.dirichlet(np.ones(n), size=REPLICATES).T
    counts = {}
    for s in cases:
        draws = rng.multinomial(10, np.full(10, 0.1), size=REPLICATES)
        counts[s] = np.vstack([np.ones((1, 10)), draws])
    return weights, {p: i for i, p in enumerate(patients)}, counts


def _compare(
    found: np.ndarray, stored: dict[str, float], tolerance: float
) -> dict[str, Any]:
    lower, upper = np.quantile(found[1:], (0.025, 0.975))
    result = {"point": float(found[0]), "lower": float(lower), "upper": float(upper)}
    gaps = [abs(result["point"] - stored["point"])]
    gaps += [abs(result[k] - stored[k]) for k in ("lower", "upper")]
    passed = gaps[0] < 1e-6 and max(gaps[1:]) <= tolerance
    return {**result, "stored": {k: stored[k] for k in result}, "passed": bool(passed)}


def _pooled_ba(
    dirs: dict[str, dict[Shard, Path]], cases: dict[int, tuple]
) -> dict[str, np.ndarray]:
    weights, position, counts = _resampling(cases)
    return {
        label: _pooled(
            {
                (s, d): _run_ba(
                    dirs[label][(s, d)], cases[s][0], cases[s][1], weights, position
                )
                for s, d in shard_keys()
            },
            counts,
        )
        for label in LABELS
    }


def _method_checks(
    ba: dict[str, np.ndarray], analysis: dict[str, Any]
) -> dict[str, Any]:
    d = ba["ce:r1"] - ba["ce:r100"]
    checks = {"D": _compare(d, analysis["baseline"]["D"], TOLERANCE_PP)}
    for method, label in (
        ("cuda", "cuda"),
        ("cuda_original", "sgd_cuda"),
        ("bs", "bs"),
    ):
        block = analysis["methods"][method]
        r = ba[f"{label}:r100"] - ba["ce:r100"]
        checks[f"{method}_R"] = _compare(r, block["R"], TOLERANCE_PP)
        checks[f"{method}_share"] = _compare(r / d, block["share"], TOLERANCE_SHARE)
        if method != "bs":
            g = ba[f"{label}:r1"] - ba["ce:r1"]
            checks[f"{method}_G"] = _compare(g, block["G"], TOLERANCE_PP)
    return checks


def crosscheck_dataset(
    config: dict[str, Any],
    analysis: dict[str, Any],
    dirs: dict[str, dict[Shard, Path]],
    report_dir: Path = REPORT_DIR,
) -> dict[str, Any]:
    """Every CUDA and BS block of one dataset recomputed from predictions and compared."""
    dirs = {**dirs, **cuda_dirs(config, report_dir)}
    checks = _method_checks(_pooled_ba(dirs, _test_cases(config)), analysis)
    passed = all(c["passed"] for c in checks.values())
    return {"replicates": REPLICATES, "checks": checks, "passed": passed}


def run_crosscheck(
    configs: list[dict[str, Any]], report_dir: Path = REPORT_DIR
) -> Path:
    """Cross-check both datasets against ``analysis.json``; write the comparison."""
    analysis = json.loads((report_dir / "analysis.json").read_text(encoding="utf-8"))
    result = {}
    for config in configs:
        name = config["dataset"]["name"]
        dirs = _selected_dirs(_specs(config))[1]
        result[name] = crosscheck_dataset(
            config, analysis["datasets"][name], dirs, report_dir
        )
    path = report_dir / "cuda_v2_crosscheck.json"
    write_json(path, result)
    return path

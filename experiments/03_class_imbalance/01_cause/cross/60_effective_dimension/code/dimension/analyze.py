"""Gates, paired patient bootstrap and rules of one dataset; writes ``report/analysis_<name>.json``."""

from __future__ import annotations

from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from imbalance_benchmark.analysis.inference.context import BootstrapContext
from imbalance_benchmark.common import read_run_record, write_json

from breadth import BOOTSTRAP_SEED, INPUT_DIM, LAMBDAS
from breadth.analyze.secondary import _patient_macro_recalls, pack_estimate

from centre import N_DRAWS, N_SPLITS
from centre.analyze import pooled

from decomposition.model import draw_weights

from intended import damage_dir

from sites.recall import contexts

from dimension import KEYS, REPORT_DIR, unit_path
from dimension.auroc import auroc_distribution
from dimension.rules import low_dimensional, material, peaking, still_learning
from dimension.spectrum import summarize_spectrum

__all__ = ["run_analyze"]

GATE_PP = 0.1
POINT_FIELDS = ("validation_ba", "train_ba", "test_ba")


class _Study:
    """Stored fits, test labels and shared bootstrap weights of one dataset."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.contexts: dict[int, BootstrapContext] = contexts(config)
        self.records = {
            (arm, key): self._damage_record(arm, *key)
            for arm in ("r1", "r100")
            for key in KEYS
        }
        replicates = self.contexts[0].n_replicates
        splits = np.repeat(np.arange(N_SPLITS), N_DRAWS)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        self.weights = draw_weights(splits, N_DRAWS, replicates, rng)
        self.n_classes = len(self.records["r1", KEYS[0]]["class_counts"])

    def _damage_record(self, arm: str, split: int, draw: int) -> dict[str, Any]:
        directory = damage_dir(self.config, split, arm, draw)
        record = read_run_record(
            directory, splits=("test",), array_fields=("labels", "preds")
        )
        if record is None:
            raise FileNotFoundError(directory)
        return record

    def labels(self, key: tuple[int, int]) -> np.ndarray:
        """Test labels of one shard, from exp-25/26's record."""
        return np.asarray(self.records["r1", key]["splits"]["test"]["labels"])

    def unit(self, name: str) -> list[dict[str, np.ndarray]]:
        """Small arrays of one unit, one entry per shard."""
        rows = []
        for key in KEYS:
            with np.load(unit_path(self.config, name, *key)) as stored:
                rows.append({field: stored[field] for field in stored.files})
        return rows

    def recalls(self, key: tuple[int, int], predictions: np.ndarray) -> np.ndarray:
        """Per-class patient-macro recall (percent) per replicate."""
        ctx = self.contexts[key[0]]
        return 100 * _patient_macro_recalls(
            ctx, self.labels(key), predictions, self.n_classes
        )

    def accuracy(
        self, unit: list[dict[str, np.ndarray]], index: int | None
    ) -> np.ndarray:
        """Pooled BA per replicate at the selected lambda, or at a fixed grid index."""
        rows = [
            self.recalls(
                key,
                row["test_predictions"][row["selected"] if index is None else index],
            ).mean(axis=0)
            for key, row in zip(KEYS, unit)
        ]
        return pooled(np.stack(rows), self.weights)


def _describe(unit: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Mean BA of every lambda, the selected lambdas and the unconverged fits."""
    index = np.array([int(row["selected"]) for row in unit])
    curves = {field: np.stack([row[field] for row in unit]) for field in POINT_FIELDS}
    return {
        **{field: values.mean(axis=0).tolist() for field, values in curves.items()},
        "selected_train_ba": float(
            curves["train_ba"][np.arange(len(unit)), index].mean()
        ),
        "selected_lambda": dict(Counter(f"{LAMBDAS[i]:g}" for i in sorted(index))),
        "unconverged": np.sum([~row["converged"] for row in unit], axis=0).tolist(),
        "patches": int(unit[0]["class_counts"].sum()),
    }


def _reproduction(
    study: _Study, units: dict[str, list[dict[str, np.ndarray]]], arm: str
) -> dict[str, float]:
    """Full-size BA against exp-25/26's stored predictions; stops beyond 0.1 pp."""
    agreement, own, stored = [], [], []
    for key, row in zip(KEYS, units[arm]):
        expected = np.asarray(study.records[arm, key]["splits"]["test"]["preds"])
        found = row["test_predictions"][row["selected"]]
        agreement.append(float(np.mean(found == expected)))
        own.append(study.recalls(key, found)[:, 0].mean())
        stored.append(study.recalls(key, expected)[:, 0].mean())
    gap = float(np.mean(own) - np.mean(stored))
    if abs(gap) > GATE_PP:
        raise ValueError(f"{arm} differs from the stored fits by {gap:.3f} pp")
    return {
        "ba": float(np.mean(own)),
        "stored_ba": float(np.mean(stored)),
        "gap_pp": gap,
        "prediction_agreement_min": min(agreement),
    }


def _rarest_class(study: _Study, unit: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Recall and AUROC of each draw's rarest class, at the selected and at every lambda."""

    def recall(index: int | None) -> np.ndarray:
        """Per-shard recall distributions at one lambda."""
        return np.stack(
            [
                study.recalls(
                    key,
                    r["test_predictions"][r["selected"] if index is None else index],
                )[int(r["rarest"])]
                for key, r in zip(KEYS, unit)
            ]
        )

    def auroc(index: int | None) -> np.ndarray:
        """Per-shard AUROC distributions at one lambda."""
        return np.stack(
            [
                auroc_distribution(
                    study.contexts[key[0]],
                    study.labels(key),
                    r["rare_probability"][r["selected"] if index is None else index],
                    int(r["rarest"]),
                )
                for key, r in zip(KEYS, unit)
            ]
        )

    own_recall, own_auroc = recall(None), auroc(None)
    packed = pack_estimate(pooled(own_auroc, study.weights))
    return {
        "patches": [int(r["class_counts"][int(r["rarest"])]) for r in unit][0],
        "recall": pack_estimate(pooled(own_recall, study.weights)),
        "auroc": packed,
        "auroc_above_chance": packed["ci_2_5"] > 0.5,
        "auroc_draws": own_auroc[:, 0].tolist(),
        "recall_by_lambda": [
            float(recall(i)[:, 0].mean()) for i in range(len(LAMBDAS))
        ],
        "auroc_by_lambda": [float(auroc(i)[:, 0].mean()) for i in range(len(LAMBDAS))],
    }


def _low_index(units: list[list[dict[str, np.ndarray]]]) -> int:
    """Smallest lambda that converged in every shard and size of the learning curve."""
    converged = np.all([row["converged"] for unit in units for row in unit], axis=0)
    return int(np.flatnonzero(converged)[0])


def _summarize(study: _Study) -> dict[str, Any]:
    protocol = study.config["protocol"]
    sizes, components = protocol["patients"], protocol["components"]
    curve = {size: study.unit(f"P{size}") for size in sizes}
    reduced = {k: study.unit(f"k{k}") for k in components}
    rare = study.unit("r100")
    low = _low_index(list(curve.values()))
    patches = {size: int(unit[0]["class_counts"].sum()) for size, unit in curve.items()}
    tuned = {size: study.accuracy(unit, None) for size, unit in curve.items()}
    loose = {size: study.accuracy(unit, low) for size, unit in curve.items()}
    top = {k: study.accuracy(unit, None) for k, unit in reduced.items()}
    reproduce = partial(_reproduction, study, {"r1": curve[sizes[-1]], "r100": rare})
    return {
        "dimension": INPUT_DIM,
        "classes": study.n_classes,
        "lambdas": list(LAMBDAS),
        "low_lambda": LAMBDAS[low],
        "gates": {arm: reproduce(arm) for arm in ("r1", "r100")},
        "spectrum": summarize_spectrum(study.config),
        "curve": {
            str(size): {
                **_describe(curve[size]),
                "tuned": pack_estimate(tuned[size]),
                "low": pack_estimate(loose[size]),
                "tuned_minus_low": material(tuned[size] - loose[size]),
            }
            for size in sizes
        },
        "peaking": peaking(loose, patches),
        "last_step": still_learning(tuned),
        "components": {
            str(k): {**_describe(reduced[k]), "tuned": pack_estimate(top[k])}
            for k in components
        },
        "low_dimensional": low_dimensional(top, tuned[sizes[-1]]),
        "r100": {**_describe(rare), "tuned": pack_estimate(study.accuracy(rare, None))},
        "rarest_class": _rarest_class(study, rare),
        "rarest_class_balanced": _rarest_class(study, curve[sizes[-1]]),
    }


def run_analyze(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write every estimate of one dataset."""
    path = report_dir / f"analysis_{config['dataset']['name']}.json"
    write_json(path, _summarize(_Study(config)))
    return path

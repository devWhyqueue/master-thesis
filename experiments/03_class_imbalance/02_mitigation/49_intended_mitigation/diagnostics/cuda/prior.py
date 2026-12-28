"""Does CUDA lack a class-prior correction? Post-hoc test on the stored exp-49 runs, no refits.

``+prior`` subtracts log(training class share) at strength 1, fixed before any result, from the
stored logits of the locked ratio-100 CUDA runs, their matched AdamW CE and the logistic CE.
``+tuned`` picks the strength per run on validation BA, 0 included. It was added after the BRACS
test result of ``+prior`` had been seen. CUDA's own knobs stay those selected without correction.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from analyze.paths import shard_keys
from breadth.analyze.secondary import _patient_macro_recalls
from centre.analyze import pooled
from imbalance_benchmark.common import read_run_record, write_json
from intended import load_protocol_config, validate_protocol
from intended.analyze import _selected_dirs, _specs, share_summary, summarize
from intended.lam import _macro_recall_mean
from intended.cuda import read_sidecar
from intended.cuda.analyze import cuda_dirs
from lora_ablation.analyze import _Design
from mitigation.data import load_shard
from prevalence.fit import class_permutation

REFERENCES = ("ce:r1", "ce:r100", "bs:r100")
CORRECTED = ("ce:r100", "ce_matched:r100", "cuda:r100")
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
THREADS = 6
THIRDS = ("head", "middle", "tail")


def prior_corrected(
    logits: np.ndarray, counts: np.ndarray, strength: float = 1.0
) -> np.ndarray:
    """Predictions after subtracting ``strength`` times the log training share of each class."""
    return (logits - strength * np.log(counts / counts.sum())).argmax(axis=1)


def tuned_strength(
    validation: dict[str, np.ndarray], cases: np.ndarray, counts: np.ndarray
) -> float:
    """Strength with the best validation patient-macro BA; ties go to the weaker correction."""
    scores = [
        _macro_recall_mean(
            validation["labels"],
            prior_corrected(validation["logits"], counts, strength),
            cases,
        )
        for strength in STRENGTHS
    ]
    return STRENGTHS[int(np.argmax(scores))]


def _load(
    directory: Path, splits: tuple[str, ...]
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int]]:
    fields = ("labels", "preds", "logits")
    record = read_run_record(directory, splits=splits, array_fields=fields)
    if record is None:
        raise ValueError(f"missing run record at {directory}")
    arrays = {
        split: {k: np.asarray(record["splits"][split][k]) for k in fields}
        for split in splits
    }
    test = arrays["test"]
    if (test["logits"].argmax(axis=1) != test["preds"]).mean() > 1e-3:
        raise ValueError(f"{directory}: stored logits do not give the predictions")
    return arrays, record["class_counts"]


def _counts(names: list[str], by_name: dict[str, int], perm: np.ndarray) -> np.ndarray:
    """Counts in label order; the draw's permutation lists classes from frequent to rare."""
    counts = np.array([by_name[n] for n in names], dtype=np.float64)
    if (np.diff(counts[perm]) > 0).any():
        raise ValueError("class counts do not follow the assigned order")
    return counts


def _label_order(names: list[str], canonical: np.ndarray) -> list[str]:
    """Class names in one split's own label order, which differs between splits."""
    return [names[i] for i in np.argsort(canonical)]


class _Shard(NamedTuple):
    """Class names in label order, frequency order and validation patients of one shard."""

    names: list[str]
    perm: np.ndarray
    cases: np.ndarray


def _variants(
    label: str, directory: Path, shard: _Shard
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Test labels, stored and corrected predictions, and the tuned strength if any."""
    if label not in CORRECTED:
        test = _load(directory, ("test",))[0]["test"]
        return test["labels"], {label: test["preds"]}, {}
    arrays, by_name = _load(directory, ("validation", "test"))
    test, counts = arrays["test"], _counts(shard.names, by_name, shard.perm)
    strength = tuned_strength(arrays["validation"], shard.cases, counts)
    variants = {
        label: test["preds"],
        f"{label}+prior": prior_corrected(test["logits"], counts),
        f"{label}+tuned": prior_corrected(test["logits"], counts, strength),
    }
    return test["labels"], variants, {label: strength}


def _run_dirs(config: dict[str, Any]) -> dict[str, dict[tuple[int, int], Path]]:
    specs = _specs(config)
    dirs = _selected_dirs({k: specs[k] for k in REFERENCES})[1]
    cuda = cuda_dirs(config)
    return {**dirs, **{k: cuda[k] for k in ("ce_matched:r100", "cuda:r100")}}


def _seen_share(directory: Path, groups: list[np.ndarray]) -> list[float]:
    """Share of all CUDA training rows drawn from each frequency third."""
    rows = np.asarray(read_sidecar(directory)["curriculum"]["seen"])
    return [float(rows[g].sum() / rows.sum()) for g in groups]


class _Scores(NamedTuple):
    """BA replicates, recall by third, tuned strengths and CUDA's exposure of one shard."""

    ba: dict[str, np.ndarray]
    thirds: dict[str, list[float]]
    strengths: dict[str, float]
    seen: list[float]


def _score_shard(
    design: _Design,
    dirs: dict[str, dict[tuple[int, int], Path]],
    cases: dict[int, np.ndarray],
    key: tuple[int, int],
) -> _Scores:
    names = _label_order(design.names, design.perms[key[0]])
    shard = _Shard(names, class_permutation(*key, len(names)), cases[key[0]])
    groups = np.array_split(shard.perm, 3)
    scores = _Scores({}, {}, {}, _seen_share(dirs["cuda:r100"][key], groups))
    for label, by_shard in dirs.items():
        labels, variants, strength = _variants(label, by_shard[key], shard)
        scores.strengths.update(strength)
        for name, preds in variants.items():
            context = design.ctxs[key[0]]
            recall = 100 * _patient_macro_recalls(context, labels, preds, len(names))
            scores.ba[name] = recall.mean(axis=0)
            scores.thirds[name] = [float(recall[g, 0].mean()) for g in groups]
    return scores


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    """BA contrasts, recall and training exposure by frequency third for one dataset."""
    design, dirs = _Design(config), _run_dirs(config)
    cases = {
        s: load_shard(config, s).val_df["case_id"].astype(str).to_numpy()
        for s in design.ctxs
    }
    with ThreadPoolExecutor(THREADS) as pool:
        score = partial(_score_shard, design, dirs, cases)
        scored = list(pool.map(score, shard_keys()))
    dists = {
        name: pooled(np.stack([s.ba[name] for s in scored]), design.weights)
        for name in scored[0].ba
    }
    return {**_contrasts(dists), **_descriptives(scored)}


def _descriptives(scored: list[_Scores]) -> dict[str, Any]:
    """Shard means by frequency third and the count of runs per tuned strength."""
    return {
        "thirds": {
            name: dict(
                zip(THIRDS, np.mean([s.thirds[name] for s in scored], axis=0).tolist())
            )
            for name in scored[0].thirds
        },
        "seen_share": dict(
            zip(THIRDS, np.mean([s.seen for s in scored], axis=0).tolist())
        ),
        "tuned_strengths": {
            label: {f"{t:g}": n for t, n in sorted(counted.items())}
            for label in CORRECTED
            for counted in [Counter(s.strengths[label] for s in scored)]
        },
    }


def _pairs(suffix: str) -> dict[str, tuple[str, str]]:
    fixed, matched = f"cuda:r100+{suffix}", f"ce_matched:r100+{suffix}"
    return {
        f"{suffix}_on_cuda": (fixed, "cuda:r100"),
        f"{suffix}_on_matched_ce": (matched, "ce_matched:r100"),
        f"augmentation_with_{suffix}": (fixed, matched),
        f"cuda_{suffix}_minus_bs": (fixed, "bs:r100"),
    }


def _contrasts(dists: dict[str, np.ndarray]) -> dict[str, Any]:
    reference = dists["ce:r100"]
    damage = dists["ce:r1"] - reference
    pairs = {
        "augmentation_without_prior": ("cuda:r100", "ce_matched:r100"),
        **_pairs("prior"),
        **_pairs("tuned"),
    }
    recovered = {k: v - reference for k, v in dists.items() if k not in REFERENCES[:2]}
    return {
        "ba": {k: float(v[0]) for k, v in dists.items()},
        "recovery": {k: summarize(v) for k, v in recovered.items()},
        "share": {k: share_summary(v / damage) for k, v in recovered.items()},
        "contrasts": {k: summarize(dists[a] - dists[b]) for k, (a, b) in pairs.items()},
    }


def main() -> None:
    """Evaluate one dataset and write its JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_protocol_config(args.config)
    validate_protocol(config)
    write_json(args.output, evaluate(config))


if __name__ == "__main__":
    main()

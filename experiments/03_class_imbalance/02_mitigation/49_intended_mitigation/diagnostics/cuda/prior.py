"""Does CUDA lack a class-prior correction? Post-hoc test on the stored exp-49 runs, no refits.

Subtracts strength * log(training class share) from the stored test logits of the locked ratio-100
CUDA runs and their matched AdamW CE. Strength 1 was fixed before any result. The sweep over the
other strengths was added after the BRACS result at 1 and is descriptive: no strength is selected,
because exp-49 stored no validation logits, so the best point of a curve is an optimistic bound.
CUDA's knobs stay those selected without the correction. Bootstrap and references are exp-49's.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from analyze.paths import shard_keys
from centre.analyze import pooled
from imbalance_benchmark.analysis.inference.context import BootstrapContext
from imbalance_benchmark.common import read_run_record, write_json
from intended import load_protocol_config, validate_protocol
from intended.analyze import _selected_dirs, _specs, share_summary, summarize
from intended.cuda import read_sidecar
from intended.cuda.analyze import cuda_dirs
from lora_ablation.analyze import _Design
from prevalence.fit import class_permutation

REFERENCES = ("ce:r1", "ce:r100", "bs:r100")
CORRECTED = ("ce_matched:r100", "cuda:r100")
STRENGTHS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
THREADS = 6
THIRDS = ("head", "middle", "tail")


def prior_corrected(
    logits: np.ndarray, counts: np.ndarray, strength: float = 1.0
) -> np.ndarray:
    """Predictions after subtracting ``strength`` times the log training share of each class."""
    return (logits - strength * np.log(counts / counts.sum())).argmax(axis=1)


def _load(directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    record = read_run_record(
        directory, splits=("test",), array_fields=("labels", "preds", "logits")
    )
    if record is None:
        raise ValueError(f"missing run record at {directory}")
    test = record["splits"]["test"]
    labels, preds, logits = (np.asarray(test[k]) for k in ("labels", "preds", "logits"))
    if (logits.argmax(axis=1) != preds).mean() > 1e-3:
        raise ValueError(f"{directory}: stored logits do not give the predictions")
    return labels, preds, logits, record["class_counts"]


def _counts(names: list[str], by_name: dict[str, int], perm: np.ndarray) -> np.ndarray:
    """Counts in label order; the draw's permutation lists classes from frequent to rare."""
    counts = np.array([by_name[n] for n in names], dtype=np.float64)
    if (np.diff(counts[perm]) > 0).any():
        raise ValueError("class counts do not follow the assigned order")
    return counts


def _label_order(names: list[str], canonical: np.ndarray) -> list[str]:
    """Class names in one split's own label order, which differs between splits."""
    return [names[i] for i in np.argsort(canonical)]


def _variants(
    label: str, directory: Path, names: list[str], perm: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Test labels and the stored predictions, plus the corrected ones where they apply."""
    labels, preds, logits, by_name = _load(directory)
    variants = {label: preds}
    if label in CORRECTED:
        counts = _counts(names, by_name, perm)
        for t in STRENGTHS:
            variants[f"{label}+{t:g}"] = prior_corrected(logits, counts, t)
    return labels, variants


def _run_dirs(config: dict[str, Any]) -> dict[str, dict[tuple[int, int], Path]]:
    specs = _specs(config)
    dirs = _selected_dirs({k: specs[k] for k in REFERENCES})[1]
    cuda = cuda_dirs(config)
    return {**dirs, **{k: cuda[k] for k in ("ce_matched:r100", "cuda:r100")}}


def _seen_share(directory: Path, groups: list[np.ndarray]) -> list[float]:
    """Share of all CUDA training rows drawn from each frequency third."""
    rows = np.asarray(read_sidecar(directory)["curriculum"]["seen"])
    return [float(rows[g].sum() / rows.sum()) for g in groups]


def _recalls(
    context: BootstrapContext, labels: np.ndarray, preds: np.ndarray, n_classes: int
) -> np.ndarray:
    """Per-class patient-macro recall (%) per replicate, all classes in one pass."""
    divisor = context.case_class_divisor
    correct = context.weights.class_sums(divisor * (preds == labels), labels, n_classes)
    return 100.0 * correct / context.weights.class_sums(divisor, labels, n_classes)


def _score_shard(
    design: _Design,
    dirs: dict[str, dict[tuple[int, int], Path]],
    shard: tuple[int, int],
) -> tuple[dict[str, np.ndarray], dict[str, list[float]], list[float]]:
    """BA replicates and recall by third of every variant, and CUDA's exposure, for one shard."""
    names = _label_order(design.names, design.perms[shard[0]])
    perm = class_permutation(*shard, len(names))
    groups = np.array_split(perm, 3)
    ba, thirds = {}, {}
    for label, by_shard in dirs.items():
        labels, variants = _variants(label, by_shard[shard], names, perm)
        for name, preds in variants.items():
            context = design.ctxs[shard[0]]
            recall = _recalls(context, labels, preds, len(names))
            ba[name] = recall.mean(axis=0)
            thirds[name] = [float(recall[g, 0].mean()) for g in groups]
    return ba, thirds, _seen_share(dirs["cuda:r100"][shard], groups)


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    """BA contrasts, recall and training exposure by frequency third for one dataset."""
    design, dirs = _Design(config), _run_dirs(config)
    with ThreadPoolExecutor(THREADS) as pool:
        scored = list(pool.map(partial(_score_shard, design, dirs), shard_keys()))
    dists = {
        name: pooled(np.stack([ba[name] for ba, _, _ in scored]), design.weights)
        for name in scored[0][0]
    }
    thirds = {name: [t[name] for _, t, _ in scored] for name in dists}
    return _summary(dists, thirds, [seen for _, _, seen in scored])


def _summary(
    dists: dict[str, np.ndarray],
    thirds: dict[str, list[list[float]]],
    seen: list[list[float]],
) -> dict[str, Any]:
    reference = dists["ce:r100"]
    damage = dists["ce:r1"] - reference
    cuda, matched = dists["cuda:r100"], dists["ce_matched:r100"]
    pairs = {
        "cuda_minus_ce+0": cuda - matched,
        "cuda_minus_bs+0": cuda - dists["bs:r100"],
    }
    for t in STRENGTHS:
        corrected = dists[f"cuda:r100+{t:g}"]
        pairs[f"cuda_minus_ce+{t:g}"] = corrected - dists[f"ce_matched:r100+{t:g}"]
        pairs[f"cuda_minus_bs+{t:g}"] = corrected - dists["bs:r100"]
    recovered = {k: v - reference for k, v in dists.items() if k not in REFERENCES[:2]}
    return {
        "ba": {k: float(v[0]) for k, v in dists.items()},
        "recovery": {k: summarize(v) for k, v in recovered.items()},
        "share": {k: share_summary(v / damage) for k, v in recovered.items()},
        "contrasts": {k: summarize(v) for k, v in pairs.items()},
        "thirds": {
            k: dict(zip(THIRDS, np.mean(v, axis=0).tolist())) for k, v in thirds.items()
        },
        "seen_share": dict(zip(THIRDS, np.mean(seen, axis=0).tolist())),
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

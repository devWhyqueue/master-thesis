"""Fit decision stumps on development populations and score transfer recommendations."""

from dataclasses import asdict, dataclass
from math import ceil

import numpy as np
from numpy.typing import NDArray

from transfer_prediction.simulation import Array, Protocol

Rows = list[dict[str, float]]
FEATURES = {
    "severity": ("minority_count",),
    "damage": ("damage_pp",),
    "decomposition": ("frequency_pp", "coverage_pp", "interaction_pp"),
}
COMPARISONS = (("damage", "severity"), ("decomposition", "damage"))


@dataclass(frozen=True)
class Stump:
    """Predict the mean development gain of the branch a population falls into."""

    feature: str
    threshold: float
    below: float
    above: float

    def predict(self, rows: Rows) -> Array:
        """Return the predicted transfer gain in percentage points."""
        values = np.array([row[self.feature] for row in rows])
        return np.where(values <= self.threshold, self.below, self.above)


def development_mask(rows: Rows, seed: int) -> NDArray[np.bool_]:
    """Assign half of every condition's populations to development."""
    rng = np.random.default_rng([seed, 1])
    conditions = [(row["minority_count"], row["rotation_deg"]) for row in rows]
    mask = np.zeros(len(rows), dtype=bool)
    for condition in dict.fromkeys(conditions):
        members = [i for i, c in enumerate(conditions) if c == condition]
        mask[rng.permutation(members)[: len(members) // 2]] = True
    return mask


def fit_stump(rows: Rows, features: tuple[str, ...], min_leaf: int) -> Stump:
    """Choose the feature and split that minimize squared error of the gain."""
    gain = np.array([row["gain_pp"] for row in rows])
    best: tuple[float, Stump] | None = None
    for feature in features:
        values = np.array([row[feature] for row in rows])
        order = np.argsort(values, kind="stable")
        x, y = values[order], gain[order]
        size = np.arange(1, len(y))
        left = np.cumsum(y)[:-1]
        right = y.sum() - left
        fit = left**2 / size + right**2 / (len(y) - size)
        valid = (size >= min_leaf) & (len(y) - size >= min_leaf) & (x[:-1] < x[1:])
        for i in np.flatnonzero(valid):
            if best is None or fit[i] > best[0]:
                stump = Stump(
                    feature,
                    float(x[i] + x[i + 1]) / 2,
                    float(left[i] / size[i]),
                    float(right[i] / (len(y) - size[i])),
                )
                best = (float(fit[i]), stump)
    if best is None:
        raise ValueError("No split leaves the minimum share in both branches.")
    return best[1]


def selection(predicted: Array, gain: Array, threshold: float) -> dict[str, Array]:
    """Score recommendations along the last axis, so resamples score in one call."""
    recommend = predicted >= threshold
    beneficial = gain >= threshold
    hits = (recommend & beneficial).sum(axis=-1)
    achieved = (gain * recommend).mean(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "mae_pp": np.abs(predicted - gain).mean(axis=-1),
            "precision": hits / recommend.sum(axis=-1),
            "recall": hits / beneficial.sum(axis=-1),
            "achieved_gain_pp": achieved,
            "selection_loss_pp": np.maximum(gain, 0).mean(axis=-1) - achieved,
        }


def _interval(values: Array) -> list[float | None]:
    if np.isnan(values).all():
        return [None, None]
    return [float(v) for v in np.nanpercentile(values, [2.5, 97.5])]


def _point(value: Array) -> float | None:
    return None if np.isnan(value) else float(value)


def evaluate(predictions: dict[str, Array], gain: Array, protocol: Protocol) -> dict:
    """Report test metrics with paired percentile bootstrap intervals."""
    rng = np.random.default_rng([protocol.seed, 2])
    index = rng.integers(len(gain), size=(protocol.bootstrap_resamples, len(gain)))
    threshold = protocol.threshold_pp
    resampled = {
        k: selection(p[index], gain[index], threshold) for k, p in predictions.items()
    }
    metrics = {
        name: {
            key: {"estimate": _point(value), "ci95": _interval(resampled[name][key])}
            for key, value in selection(p, gain, threshold).items()
        }
        for name, p in predictions.items()
    }
    differences = {
        f"{a}_minus_{b}": {
            key: _interval(resampled[a][key] - resampled[b][key])
            for key in ("mae_pp", "achieved_gain_pp")
        }
        for a, b in COMPARISONS
    }
    return {"metrics": metrics, "paired_difference_ci95": differences}


def baselines(gain: Array) -> dict[str, float]:
    """Gains over always weighting for fixed policies and per-population selection."""
    return {
        "always_transfer_pp": float(gain.mean()),
        "perfect_selection_pp": float(np.maximum(gain, 0).mean()),
    }


def relevance(rows: Rows, threshold: float) -> dict:
    """Summarize practical effect sizes before any prediction is interpreted."""
    gain = np.array([row["gain_pp"] for row in rows])
    perfect = float(np.maximum(gain, 0).mean())
    groups: dict[tuple[float, float], Rows] = {}
    for row in rows:
        groups.setdefault((row["minority_count"], row["rotation_deg"]), []).append(row)
    return {
        "conditions": [
            _condition(key, members, threshold) for key, members in groups.items()
        ],
        "share_helps": float((gain >= threshold).mean()),
        "share_harms": float((gain <= -threshold).mean()),
        "perfect_over_weighting_pp": perfect,
        "perfect_over_best_fixed_pp": perfect - max(0.0, float(gain.mean())),
        "correlation_with_gain": {
            "all": _correlations(rows),
            **{
                f"rotation_{rotation:g}": _correlations(
                    [row for row in rows if row["rotation_deg"] == rotation]
                )
                for rotation in dict.fromkeys(row["rotation_deg"] for row in rows)
            },
        },
    }


def _correlations(rows: Rows) -> dict[str, float]:
    gain = [row["gain_pp"] for row in rows]
    return {
        key: float(np.corrcoef([row[key] for row in rows], gain)[0, 1])
        for features in FEATURES.values()
        for key in features
    }


def _condition(
    key: tuple[float, float], rows: Rows, threshold: float
) -> dict[str, float]:
    gain = np.array([row["gain_pp"] for row in rows])
    means = {
        f"mean_{name}": float(np.mean([row[name] for row in rows]))
        for name in (
            "gain_pp",
            "balanced_gain_pp",
            "damage_pp",
            "frequency_pp",
            "coverage_pp",
            "interaction_pp",
        )
    }
    return {
        "minority_count": key[0],
        "rotation_deg": key[1],
        **means,
        "share_helps": float((gain >= threshold).mean()),
        "share_harms": float((gain <= -threshold).mean()),
    }


def analyze(rows: Rows, protocol: Protocol) -> dict:
    """Split populations, fit one stump per predictor and evaluate on test populations."""
    mask = development_mask(rows, protocol.seed)
    for row, development in zip(rows, mask, strict=True):
        row["development"] = bool(development)
    development = [row for row, d in zip(rows, mask, strict=True) if d]
    test = [row for row, d in zip(rows, mask, strict=True) if not d]
    min_leaf = ceil(protocol.min_leaf_fraction * len(development))
    stumps = {name: fit_stump(development, f, min_leaf) for name, f in FEATURES.items()}
    gain = np.array([row["gain_pp"] for row in test])
    predictions = {name: stump.predict(test) for name, stump in stumps.items()}
    return {
        "relevance": relevance(rows, protocol.threshold_pp),
        "stumps": {name: asdict(stump) for name, stump in stumps.items()},
        "test_baselines": baselines(gain),
        **evaluate(predictions, gain, protocol),
    }

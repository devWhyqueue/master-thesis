"""Pair populations that give the learner exactly the same observations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Positions = NDArray[np.int64]
Decisions = NDArray[np.bool_]
Scores = NDArray[np.float64]


@dataclass(frozen=True)
class Protocol:
    """Simulation grid for a classifier that collapses under the skewed prior."""

    regions: int
    draws: int
    seed: int
    head_to_tail: int
    missing_fractions: list[float]
    agreement_probabilities: list[float]

    def __post_init__(self) -> None:
        if self.draws < 2 or self.regions < 1:
            raise ValueError("Need at least two draws and one region.")
        for fraction in self.missing_fractions:
            if (
                not 0 <= fraction < 1
                or not (self.regions * float(fraction)).is_integer()
            ):
                raise ValueError(
                    "Withhold a whole number of regions and retain at least one."
                )
            if self.head_to_tail <= 2 / (1 - fraction):
                raise ValueError("Skew must force majority predictions on every cell.")
        if not all(0.5 <= q <= 1 for q in self.agreement_probabilities):
            raise ValueError("Rule agreement must lie between 0.5 and 1.")


def draw_pairs(protocol: Protocol) -> tuple[Positions, Positions, Scores]:
    """Share the observed side, nested masking order and latent noise across conditions."""
    rng = np.random.default_rng(protocol.seed)
    shape = (protocol.draws, protocol.regions)
    side = rng.integers(2, size=(protocol.draws, 1), dtype=np.int64)
    order = rng.random(shape).argsort(axis=1).astype(np.int64)
    return side, order, rng.random(shape)


def complete_world(
    observed: Positions, side: Positions, noise: Scores, q: float
) -> Positions:
    """Reveal held-out positions only for scoring, the oracle and full-support controls."""
    return np.where(observed >= 0, observed, np.where(noise < q, side, 1 - side))


def empirical_classifier(observed: Positions, ratio: int) -> Decisions:
    """Compare training masses in each cell. Missing minority positions are coded -1."""
    seen = (observed >= 0).sum(axis=1, keepdims=True)
    minority_mass = (observed[:, :, None] == np.arange(2)) / seen[:, :, None]
    majority_mass = ratio / (2 * observed.shape[1])
    return minority_mass > majority_mass


def transfer_classifier(observed: Positions) -> Decisions:
    """Use the most frequent observed minority side wherever minority data are absent."""
    right = (observed == 1).sum(axis=1, keepdims=True)
    left = (observed == 0).sum(axis=1, keepdims=True)
    prediction = np.where(observed < 0, right > left, observed)
    return prediction[:, :, None] == np.arange(2)


def accuracy(decisions: Decisions, truth: Positions) -> Scores:
    """Compute population balanced accuracy in percent for each simulated world."""
    minority_correct = np.take_along_axis(decisions, truth[:, :, None], axis=2)
    return 50 * (minority_correct.mean(axis=(1, 2)) + (~decisions).mean(axis=(1, 2)))


def ceiling(missing: float, q: float) -> float:
    """Maximum expected recovery share for learners restricted to observed data."""
    return 1 - 2 * missing * (1 - q)


def _accuracy_by_condition(
    observed: Positions, truth: Positions, ratio: int
) -> dict[str, Scores]:
    return {
        "balanced_full": accuracy(empirical_classifier(truth, 1), truth),
        "frequency_only": accuracy(empirical_classifier(truth, ratio), truth),
        "imbalanced": accuracy(empirical_classifier(observed, ratio), truth),
        "coverage_only": accuracy(empirical_classifier(observed, 1), truth),
        "transfer": accuracy(transfer_classifier(observed), truth),
        "oracle": accuracy(truth[:, :, None] == np.arange(2), truth),
    }


def _summarize(scores: dict[str, Scores]) -> dict[str, float]:
    balanced = scores["balanced_full"]
    baseline = scores["imbalanced"]
    damage = balanced - baseline
    frequency = balanced - scores["frequency_only"]
    coverage = balanced - scores["coverage_only"]
    reweighted = scores["coverage_only"] - baseline
    transferred = scores["transfer"] - baseline
    shares = transferred / damage
    return {
        **{f"ba_{key}_pct": float(value.mean()) for key, value in scores.items()},
        "damage_pp": float(damage.mean()),
        "frequency_pp": float(frequency.mean()),
        "coverage_pp": float(coverage.mean()),
        "interaction_pp": float((damage - frequency - coverage).mean()),
        "reweighted_pp": float(reweighted.mean()),
        "transfer_pp": float(transferred.mean()),
        "reweighted_share": float((reweighted / damage).mean()),
        "transfer_share": float(shares.mean()),
        "transfer_share_mcse": float(shares.std(ddof=1) / np.sqrt(shares.size)),
    }


def simulate(protocol: Protocol) -> list[dict[str, float]]:
    """Evaluate every matched condition on paired draws without sampling a test set."""
    side, order, noise = draw_pairs(protocol)
    results = []
    for missing in protocol.missing_fractions:
        observed = np.where(order < round(missing * protocol.regions), -1, side)
        for q in protocol.agreement_probabilities:
            truth = complete_world(observed, side, noise, q)
            scores = _accuracy_by_condition(observed, truth, protocol.head_to_tail)
            results.append(
                {
                    "missing": missing,
                    "agreement": q,
                    "expected_ceiling": ceiling(missing, q),
                    **_summarize(scores),
                }
            )
    return results

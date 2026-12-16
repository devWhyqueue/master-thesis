"""Simulate three Gaussian classes and score both mitigations on paired draws."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Estimate = tuple[Array, Array]
MINORITY = 2


@dataclass(frozen=True)
class Protocol:
    """Population grid, sampling budget and selection settings."""

    seed: int
    populations_per_condition: int
    minority_counts: list[int]
    rotations_deg: list[float]
    separation_range: list[float]
    principal_sd: list[float]
    budget: int
    diagnostic_draws: int
    evaluation_draws: int
    test_per_class: int
    ridge: float
    threshold_pp: float
    min_leaf_fraction: float
    bootstrap_resamples: int

    def __post_init__(self) -> None:
        if self.budget % 3:
            raise ValueError("The balanced allocation needs a budget divisible by 3.")
        for count in self.minority_counts:
            if not 2 <= count < self.budget // 3 or (self.budget - count) % 2:
                raise ValueError(
                    "Minority counts need two common classes of equal size."
                )
        if self.populations_per_condition < 2 or min(self.separation_range) <= 0:
            raise ValueError(
                "Need two populations per condition and positive separation."
            )

    def allocation(self, minority_count: int) -> tuple[int, int, int]:
        """Split the fixed budget equally between the two common classes."""
        common = (self.budget - minority_count) // 2
        return common, common, minority_count


@dataclass(frozen=True)
class Population:
    """One generating distribution. Only the minority count reaches any predictor."""

    minority_count: int
    rotation_deg: float
    separation: float
    orientation_deg: float


def covariance(angle_deg: float, principal_sd: list[float]) -> Array:
    """Rotate a diagonal covariance with the given principal standard deviations."""
    angle = np.deg2rad(angle_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return rotation @ np.diag(np.square(principal_sd)) @ rotation.T


def geometry(population: Population, principal_sd: list[float]) -> Estimate:
    """Place class means on an equilateral triangle with the minority at the top."""
    angles = np.deg2rad([210.0, 330.0, 90.0])
    radius = population.separation / np.sqrt(3)
    means = radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    common = covariance(population.orientation_deg, principal_sd)
    minority = covariance(
        population.orientation_deg + population.rotation_deg, principal_sd
    )
    return means, np.stack([common, common, minority])


def sample(
    truth: Estimate, counts: tuple[int, ...], draws: int, rng: np.random.Generator
) -> list[Array]:
    """Draw an array of shape (draws, count, 2) for each class."""
    means, covs = truth
    factors = np.linalg.cholesky(covs)
    return [
        means[k] + rng.standard_normal((draws, n, 2)) @ factors[k].T
        for k, n in enumerate(counts)
    ]


def estimate(samples: list[Array], ridge: float) -> Estimate:
    """Estimate class means and ridge-regularized sample covariances per draw."""
    means = np.stack([x.mean(axis=1) for x in samples], axis=1)
    centered = [x - x.mean(axis=1, keepdims=True) for x in samples]
    covs = np.stack(
        [np.einsum("dni,dnj->dij", c, c) / (c.shape[1] - 1) for c in centered], axis=1
    )
    return means, covs + ridge * np.eye(2)


def transfer(covs: Array, counts: tuple[int, ...]) -> Array:
    """Replace only the minority covariance with the pooled common-class estimate."""
    weights = np.array([counts[0] - 1, counts[1] - 1]) / (counts[0] + counts[1] - 2)
    transferred = covs.copy()
    transferred[:, MINORITY] = np.einsum("k,dkij->dij", weights, covs[:, :MINORITY])
    return transferred


def balanced_accuracy(fit: Estimate, log_priors: Array, test: Array) -> Array:
    """Score Gaussian discriminants on class-blocked balanced test sets, in percent."""
    means, covs = fit
    delta = test[:, :, None, :] - means[:, None]
    distance = np.einsum("dnki,dkij,dnkj->dnk", delta, np.linalg.inv(covs), delta)
    score = log_priors - 0.5 * (distance + np.log(np.linalg.det(covs))[:, None])
    predicted = score.argmax(axis=2).reshape(len(test), 3, -1)
    return 100 * (predicted == np.arange(3)[:, None]).mean(axis=(1, 2))


def condition_scores(
    population: Population, protocol: Protocol, draws: int, rng: np.random.Generator
) -> dict[str, Array]:
    """Score all conditions on shared test sets and per-allocation training samples."""
    truth = geometry(population, protocol.principal_sd)
    test = np.concatenate(
        sample(truth, (protocol.test_per_class,) * 3, draws, rng), axis=1
    )
    reference = (protocol.budget // 3,) * 3
    counts = protocol.allocation(population.minority_count)
    balanced = estimate(sample(truth, reference, draws, rng), protocol.ridge)
    imbalanced = estimate(sample(truth, counts, draws, rng), protocol.ridge)
    equal, skewed = np.zeros(3), np.log(np.asarray(counts) / protocol.budget)
    return {
        "B": balanced_accuracy(balanced, equal, test),
        "F": balanced_accuracy(balanced, skewed, test),
        "C": balanced_accuracy(imbalanced, equal, test),
        "R": balanced_accuracy(imbalanced, skewed, test),
        "transfer": balanced_accuracy(
            (imbalanced[0], transfer(imbalanced[1], counts)), equal, test
        ),
        "balanced_transfer": balanced_accuracy(
            (balanced[0], transfer(balanced[1], reference)), equal, test
        ),
    }


def diagnose(scores: dict[str, Array]) -> dict[str, float]:
    """Average the damage decomposition over diagnostic draws."""
    damage = scores["B"] - scores["R"]
    frequency = scores["B"] - scores["F"]
    coverage = scores["B"] - scores["C"]
    return {
        "ba_reference_pct": float(scores["B"].mean()),
        "damage_pp": float(damage.mean()),
        "frequency_pp": float(frequency.mean()),
        "coverage_pp": float(coverage.mean()),
        "interaction_pp": float((damage - frequency - coverage).mean()),
    }


def outcome(scores: dict[str, Array]) -> dict[str, float]:
    """Average transfer gains over fresh evaluation draws."""
    gain = scores["transfer"] - scores["C"]
    return {
        "ba_weighting_pct": float(scores["C"].mean()),
        "ba_transfer_pct": float(scores["transfer"].mean()),
        "gain_pp": float(gain.mean()),
        "gain_se_pp": float(gain.std(ddof=1) / np.sqrt(gain.size)),
        "balanced_gain_pp": float((scores["balanced_transfer"] - scores["B"]).mean()),
    }


def populations(protocol: Protocol) -> list[Population]:
    """Draw separation and common orientation independently for every condition."""
    rng = np.random.default_rng(np.random.SeedSequence(protocol.seed).spawn(1)[0])
    grid = list(product(protocol.minority_counts, protocol.rotations_deg))
    conditions = [c for c in grid for _ in range(protocol.populations_per_condition)]
    low, high = protocol.separation_range
    separation = rng.uniform(low, high, len(conditions))
    orientation = rng.uniform(0.0, 180.0, len(conditions))
    return [
        Population(int(m), float(r), float(s), float(o))
        for (m, r), s, o in zip(conditions, separation, orientation, strict=True)
    ]


def simulate(protocol: Protocol) -> list[dict[str, float]]:
    """Diagnose damage and measure gains on independent draws for each population."""
    members = populations(protocol)
    seeds = np.random.SeedSequence(protocol.seed).spawn(1 + len(members))[1:]
    rows = []
    for population, seed in zip(members, seeds, strict=True):
        diagnostic, evaluation = (np.random.default_rng(s) for s in seed.spawn(2))
        draws = (protocol.diagnostic_draws, protocol.evaluation_draws)
        rows.append(
            {
                **asdict(population),
                **diagnose(
                    condition_scores(population, protocol, draws[0], diagnostic)
                ),
                **outcome(condition_scores(population, protocol, draws[1], evaluation)),
            }
        )
    return rows

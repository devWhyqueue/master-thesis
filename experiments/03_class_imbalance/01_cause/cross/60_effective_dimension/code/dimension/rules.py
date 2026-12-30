"""The decision rules fixed in the config header, applied to bootstrap distributions."""

from __future__ import annotations

import numpy as np
from breadth import INPUT_DIM
from breadth.analyze.secondary import pack_estimate

__all__ = [
    "low_dimensional",
    "material",
    "peaking",
    "still_learning",
]

THRESHOLD_PP = 1.0
MAX_COMPONENTS = INPUT_DIM // 10

Estimate = dict[str, float | bool]


def material(difference: np.ndarray) -> Estimate:
    """Estimate with its interval; passes at >= 1 pp with a lower bound above zero."""
    packed = pack_estimate(difference)
    passes = packed["point"] >= THRESHOLD_PP and packed["ci_2_5"] > 0
    return {**packed, "material": bool(passes)}


def peaking(
    curve: dict[int, np.ndarray], patches: dict[int, int]
) -> dict[str, Estimate]:
    """Drop of the barely penalized curve between neighbouring sizes around N = d."""
    sizes = sorted(curve)
    return {
        f"{low}_to_{high}": material(curve[low] - curve[high])
        for low, high in zip(sizes, sizes[1:])
        if patches[low] <= 2 * INPUT_DIM and patches[high] >= INPUT_DIM / 2
    }


def low_dimensional(
    components: dict[int, np.ndarray], full: np.ndarray
) -> dict[str, dict[str, dict[str, float]] | int | bool | None]:
    """BA lost by keeping only the top k components, and the smallest k within 1 pp."""
    lost = {k: pack_estimate(full - components[k]) for k in sorted(components)}
    near = [k for k, value in lost.items() if value["point"] <= THRESHOLD_PP]
    return {
        "lost": {str(k): value for k, value in lost.items()},
        "smallest_k": min(near, default=None),
        "low_dimensional": bool(near) and min(near) <= MAX_COMPONENTS,
    }


def still_learning(curve: dict[int, np.ndarray]) -> dict[str, float]:
    """BA gain over the last step of the tuned curve."""
    *_, previous, last = sorted(curve)
    return pack_estimate(curve[last] - curve[previous])

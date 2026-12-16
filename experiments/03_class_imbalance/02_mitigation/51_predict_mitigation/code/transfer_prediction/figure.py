"""Covariance illustration and transfer-gain heatmap for the report and slides."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle

from transfer_prediction.simulation import Population, Protocol, geometry, sample

CLASSES = (("Common A", "#257de0"), ("Common B", "#f47230"), ("Minority", "#00b894"))
TITLES = {0.0: "Identical", 45.0: "Partially shared", 90.0: "Perpendicular"}
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#dc3c3d", "#efefef", "#257de0"])
INK, MUTED = "#191919", "#666666"
STYLE = {
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.hashsalt": "transfer-prediction",
}


def _ellipse(axis: Axes, center: np.ndarray, cov: np.ndarray, style: dict) -> None:
    values, vectors = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    width, height = 4 * np.sqrt(values[::-1])
    axis.add_patch(
        Ellipse(
            (float(center[0]), float(center[1])),
            width,
            height,
            angle=angle,
            fill=False,
            **style,
        )
    )


def _covariance_panel(axis: Axes, rotation: float, protocol: Protocol) -> None:
    truth = geometry(Population(8, rotation, 3.0, 30.0), protocol.principal_sd)
    clouds = sample(truth, (150, 150, 150), 1, np.random.default_rng(51))
    for (name, color), cloud, mean, cov in zip(CLASSES, clouds, *truth, strict=True):
        axis.scatter(*cloud[0].T, s=9, color=color, alpha=0.35, linewidths=0)
        _ellipse(axis, mean, cov, {"edgecolor": color, "linewidth": 2.5, "label": name})
    style = {
        "edgecolor": INK,
        "linewidth": 1.6,
        "linestyle": "--",
        "label": "Transferred shape",
    }
    _ellipse(axis, truth[0][2], truth[1][0], style)
    axis.set_title(
        f"{TITLES.get(rotation, '')} ({rotation:g}°)", fontsize=24, color=INK
    )
    axis.set(xlim=(-4.6, 4.6), ylim=(-3.3, 5.0), aspect="equal", xticks=[], yticks=[])
    axis.spines[:].set_color("#d8d5cd")


def _conditions_figure(protocol: Protocol) -> Figure:
    figure = Figure(figsize=(9, 8.4))
    *panels, key = figure.subplots(2, 2).flatten()
    for axis, rotation in zip(panels, protocol.rotations_deg, strict=True):
        _covariance_panel(axis, rotation, protocol)
    handles, labels = panels[0].get_legend_handles_labels()
    key.axis("off")
    key.legend(
        handles, labels, loc="center", frameon=False, fontsize=23, handlelength=1.8
    )
    figure.subplots_adjust(
        left=0.02, right=0.98, top=0.95, bottom=0.02, hspace=0.14, wspace=0.06
    )
    return figure


def _cell(axis: Axes, x: int, y: int, condition: dict, threshold: float) -> None:
    gain = condition["mean_gain_pp"]
    meaningful = abs(gain) >= threshold
    axis.text(
        x,
        y - 0.18,
        f"{gain:+.1f} pp",
        ha="center",
        va="center",
        fontsize=21,
        weight="bold" if meaningful else "normal",
        color=INK if meaningful else MUTED,
    )
    detail = (
        f"helps {condition['share_helps']:.0%}\nharms {condition['share_harms']:.0%}"
    )
    axis.text(x, y + 0.2, detail, ha="center", va="center", fontsize=15, color=INK)
    if meaningful:
        axis.add_patch(
            Rectangle(
                (x - 0.47, y - 0.47),
                0.94,
                0.94,
                fill=False,
                edgecolor=INK,
                linewidth=2.2,
            )
        )


def _gain_figure(conditions: list[dict], protocol: Protocol) -> Figure:
    counts, rotations = protocol.minority_counts, protocol.rotations_deg
    grid = np.array(
        [
            [
                next(
                    c["mean_gain_pp"]
                    for c in conditions
                    if c["minority_count"] == m and c["rotation_deg"] == r
                )
                for r in rotations
            ]
            for m in counts
        ]
    )
    limit = np.abs(grid).max()
    figure = Figure(figsize=(9, 5.6))
    axis = figure.add_axes((0.15, 0.15, 0.62, 0.78))
    image = axis.imshow(grid, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    for edge in (i + 0.5 for i in range(max(grid.shape) - 1)):
        axis.axhline(edge, color="white", linewidth=5)
        axis.axvline(edge, color="white", linewidth=5)
    for condition in conditions:
        x = rotations.index(condition["rotation_deg"])
        _cell(
            axis,
            x,
            counts.index(condition["minority_count"]),
            condition,
            protocol.threshold_pp,
        )
    axis.set_xticks(
        range(len(rotations)), [f"{r:g}°\n{TITLES.get(r, '')}" for r in rotations]
    )
    axis.set_yticks(range(len(counts)), [str(m) for m in counts])
    axis.tick_params(length=0, labelsize=17, colors=MUTED)
    axis.spines[:].set_visible(False)
    axis.set_xlabel("Minority covariance rotation", fontsize=18, labelpad=10)
    axis.set_ylabel("Minority training examples", fontsize=18, labelpad=10)
    bar = figure.colorbar(image, cax=figure.add_axes((0.80, 0.15, 0.025, 0.78)))
    bar.set_label("Mean transfer gain (pp)", fontsize=17, labelpad=12)
    bar.ax.tick_params(labelsize=15, colors=MUTED)
    bar.ax.spines[:].set_visible(False)
    return figure


def render(conditions: list[dict], protocol: Protocol, report: Path) -> None:
    """Save both figures as PDF for the report and SVG for slides."""
    with mpl.rc_context(STYLE):
        for name, figure in (
            ("conditions", _conditions_figure(protocol)),
            ("gain", _gain_figure(conditions, protocol)),
        ):
            figure.savefig(report / f"{name}.pdf", metadata={"CreationDate": None})
            figure.savefig(report / f"{name}.svg", metadata={"Date": None})

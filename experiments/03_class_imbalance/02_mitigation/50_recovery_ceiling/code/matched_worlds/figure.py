"""Directly labelled recovery curves for the report and meeting slides."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def _label(axis: Axes, x: float, end: float, q: float, color: str) -> None:
    axis.text(
        1.05 * x,
        end,
        f"{100 * end:g}%",
        color=color,
        fontsize=20,
        weight="bold",
        va="center",
    )
    label = f"Rule holds {q:.0%} of the time"
    if q == 0.5:
        label = "Chance agreement\nSame as reweighting"
    axis.text(1.24 * x, end, label, color=color, fontsize=15, va="center")


def _plot_series(axis: Axes, results: list[dict[str, float]], q: float) -> None:
    color, marker = {1.0: ("#c50e1f", "o"), 0.5: ("#717171", "D")}.get(
        q, ("#222222", "s")
    )
    rows = sorted(
        (r for r in results if r["agreement"] == q), key=lambda r: r["missing"]
    )
    missing = [r["missing"] for r in rows]
    expected = [r["expected_ceiling"] for r in rows]
    measured = [r["transfer_share"] for r in rows]
    axis.plot(
        missing, expected, color=color, linewidth=3, linestyle="--" if q == 0.5 else "-"
    )
    axis.scatter(
        missing,
        measured,
        color=color,
        marker=marker,
        s=90,
        zorder=4,
        edgecolors="white",
    )
    _label(axis, missing[-1], expected[-1], q, color)


def _style(axis: Axes, missing: list[float]) -> None:
    axis.set_xticks(missing)
    axis.set_yticks(np.arange(0, 1.01, 0.25))
    axis.set_xlim(-0.02, max(missing) + 0.02)
    axis.set_ylim(0, 1.07)
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.tick_params(length=0, pad=10, labelsize=16, colors="#555555")
    axis.spines[:].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#d8d5cd", linewidth=1)
    axis.set_xlabel("Regions missing minority examples", fontsize=17, labelpad=13)
    axis.set_ylabel("Damage recovered", fontsize=17, labelpad=13)


def render(results: list[dict[str, float]], report: Path) -> None:
    """Save vector output at report scale and as a self-contained slide graphic."""
    with mpl.rc_context(
        {
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.hashsalt": "matched-worlds",
        }
    ):
        figure = Figure(figsize=(13, 5.2))
        axis = figure.add_axes((0.115, 0.23, 0.54, 0.71))
        _style(axis, sorted({r["missing"] for r in results}))
        for q in sorted({r["agreement"] for r in results}):
            _plot_series(axis, results, q)
        figure.savefig(report / "recovery.pdf", metadata={"CreationDate": None})
        figure.savefig(report / "recovery.svg", metadata={"Date": None})

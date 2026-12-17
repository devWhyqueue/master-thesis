"""Render ``tables.tex`` and the validation learning-curve figure from ``analysis.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from efficient_lora import CHECKPOINTS, RECIPES
from efficient_lora.report.tables import confirmation_tables, pilot_tables

__all__ = ["render_report"]

_COLORS = {"A": "#257de0", "B": "#f47230"}
_INK, _MUTED = "#191919", "#666666"
_SPLITS = (0, 1, 2)


def _panel(axis: Any, pilot: dict[str, Any], split: int) -> None:
    for recipe in RECIPES:
        curve = pilot["curves"][f"{split}_{recipe}"]
        values = [curve[str(t)]["val_ba"] for t in CHECKPOINTS]
        axis.plot(
            CHECKPOINTS,
            values,
            color=_COLORS[recipe],
            lw=2,
            marker="o",
            ms=6,
            label=f"Recipe {recipe}",
        )
        axis.annotate(
            recipe,
            (CHECKPOINTS[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=_INK,
            fontsize=9,
        )
    diagnostic = pilot["selection"]["diagnostic"][str(split)]
    axis.axhline(
        diagnostic["original_lora_mlr"],
        color=_MUTED,
        lw=1,
        ls="--",
        label="Original LoRA, MLR",
    )
    axis.axhline(
        diagnostic["pretrained_mlr"],
        color=_MUTED,
        lw=1,
        ls=":",
        label="Pretrained, MLR",
    )
    selected = pilot["selection"]["selected"][str(split)]
    axis.set_title(
        f"Split {split}: selected {selected['recipe']}{selected['step']}",
        fontsize=10,
        color=_INK,
    )
    axis.set_xticks(CHECKPOINTS)
    axis.grid(axis="y", color="#e5e5e5", lw=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def learning_curves(pilot: dict[str, Any], path: Path) -> None:
    """Validation BA of the balanced MLR readout per checkpoint (draw 0, rho 100), one panel per split."""
    plt.switch_backend("Agg")
    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)
    for split, axis in zip(_SPLITS, axes):
        _panel(axis, pilot, split)
        axis.set_xlabel("Optimizer steps", fontsize=9)
    axes[0].set_ylabel("Validation BA (%)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8
    )
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(path)
    plt.close(figure)


def render_report(analysis: dict[str, Any], report_dir: Path) -> None:
    """Write the results tables (pilot, then confirmation if it ran) and the learning-curve figure."""
    learning_curves(analysis["pilot"], report_dir / "learning_curves.pdf")
    parts = pilot_tables(analysis["pilot"])
    if analysis["confirmation"] is not None:
        parts += confirmation_tables(analysis["confirmation"])
    (report_dir / "tables.tex").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

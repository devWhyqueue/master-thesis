"""Tabular fragments (captions live in ``results.tex``) and the recovery-share figure from ``analysis.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from lora_tcga.report import _ci, _tabular

from lora_crt import ARMS

__all__ = ["render"]

_POINT, _INK, _MUTED, _GRID = "#257de0", "#191919", "#666666", "#e5e5e5"
_ARM_LABEL = {"r1": "$\\rho=1$", "r100": "$\\rho=100$"}


def _ba(analysis: dict[str, Any]) -> str:
    ba = analysis["ba"]
    rows = [
        f"Frozen CE & {_ci(ba['ce:r1'])} & {_ci(ba['ce:r100'])} \\\\",
        f"Frozen BS & = CE & {_ci(ba['bs:r100'])} \\\\",
        f"LoRA cRT & {_ci(ba['lora:r1'])} & {_ci(ba['lora:r100'])} \\\\",
    ]
    return _tabular("lrr", "Method & $\\rho=1$ & $\\rho=100$", rows)


def _contrasts(analysis: dict[str, Any]) -> str:
    lora, bs, sgd = analysis["lora"], analysis["bs"], analysis["exp49_crt"]
    rows = [
        f"Frozen BS & {_ci(bs['R'])} & {_ci(bs['share'])} & 0 & {_ci(bs['R'])} \\\\",
        f"cRT, SGD head & {_ci(sgd['R'])} & {_ci(sgd['share'])} & {_ci(sgd['G'])} & "
        f"{_ci(sgd['R_minus_G'])} \\\\",
        f"LoRA cRT & {_ci(lora['R'])} & {_ci(lora['share'])} & {_ci(lora['G'])} & "
        f"{_ci(lora['R_minus_G'])} \\\\",
        f"\\midrule\nLoRA cRT $-$ BS & {_ci(analysis['lora_minus_bs'])} & & & "
        f"{_ci(analysis['specific_minus_bs'])} \\\\",
    ]
    return _tabular("lrrrr", "Method & $R$ & $R/D$ & $G$ & $R-G$", rows)


def _diagnostics(analysis: dict[str, Any]) -> str:
    diag = analysis["diagnostics"]
    rows = [
        f"{_ARM_LABEL[arm]} & {diag[arm]['train_ba']:.2f} & {diag[arm]['val_ba']:.2f} & "
        f"{diag[arm]['head_val_ba']:.2f} & {diag[arm]['val_cosine']:.3f} \\\\"
        for arm in ARMS
    ]
    header = "Arm & Train BA & Val BA & Head val BA & Cosine"
    return _tabular("lrrrr", header, rows)


def _share_figure(analysis: dict[str, Any], path: Path) -> None:
    rows = [
        ("Frozen BS", analysis["bs"]["share"]),
        ("cRT, SGD head", analysis["exp49_crt"]["share"]),
        ("LoRA cRT", analysis["lora"]["share"]),
        ("LoRA cRT, $R-G$", analysis["lora"]["specific_share"]),
    ]
    plt.switch_backend("Agg")
    figure, axis = plt.subplots(figsize=(5.2, 2.4))
    for y, (_, block) in enumerate(reversed(rows)):
        axis.plot([block["lower"], block["upper"]], [y, y], color=_POINT, lw=2)
        axis.plot(block["point"], y, "o", color=_POINT, ms=7, mec="white", mew=1.5)
        axis.annotate(
            f"{block['point']:.2f}",
            (block["point"], y),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=_INK,
        )
    axis.axvline(1.0, color=_MUTED, lw=1, ls="--")
    axis.set_yticks(range(len(rows)), [name for name, _ in reversed(rows)], fontsize=9)
    axis.set_ylim(-0.6, len(rows) - 0.3)
    axis.set_xlabel("Share of the frozen-CE damage recovered", fontsize=9, color=_INK)
    axis.grid(axis="x", color=_GRID, lw=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def render(analysis: dict[str, Any], report_dir: Path) -> None:
    """Write ``tab_*.tex`` fragments and ``recovery_share.pdf``."""
    _share_figure(analysis, report_dir / "recovery_share.pdf")
    parts = {
        "ba": _ba(analysis),
        "contrasts": _contrasts(analysis),
        "diagnostics": _diagnostics(analysis),
    }
    for name, text in parts.items():
        (report_dir / f"tab_{name}.tex").write_text(text, encoding="utf-8")

"""Tabular fragments (captions live in ``results.tex``) and the validation-gain figure from ``analysis.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from lora_tcga import CHECKPOINTS, SPLITS, STEP0, STOP_MIN_GAIN_PP

__all__ = ["render"]

_SERIES = ("#257de0", "#f47230", "#00b894")
_INK, _MUTED, _GRID = "#191919", "#666666", "#e5e5e5"
_STEPS = (STEP0, *CHECKPOINTS)


def _tabular(spec: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n"
        "\\bottomrule\n\\end{tabular}\n"
    )


def _ci(block: dict[str, float], digits: int = 2) -> str:
    return f"{block['point']:.{digits}f} [{block['lower']:.{digits}f}, {block['upper']:.{digits}f}]"


def _name(step: int) -> str:
    return "Step 0" if step == STEP0 else f"A{step}"


def _screening(screen: dict[str, Any]) -> str:
    selection = screen["selection"]
    decision = selection["decision"]
    rows = []
    for s in SPLITS:
        scores = selection["scores"][str(s)]
        chosen = selection["selected"][str(s)]["step"]
        cells = " & ".join(f"{scores[str(t)]:.2f}" for t in _STEPS)
        gain = decision["split_gain"][str(s)]
        rows.append(f"{s} & {cells} & {_name(chosen)} & {gain:+.2f} \\\\")
    rows.append(
        f"\\midrule\nMean & \\multicolumn{{5}}{{l}}{{positive gain in {decision['positive_splits']} of 3 splits}} "
        f"& {decision['mean_gain']:+.2f} \\\\"
    )
    header = "Split & " + " & ".join(_name(t) for t in _STEPS) + " & Selected & Gain"
    return _tabular("lrrrrlr", header, rows)


def _readout_means(points: list[dict[str, Any]]) -> list[float]:
    """Train BA, val BA, head val BA, val cosine and val relative L2, averaged over splits."""
    rows = [
        (
            p["train_ba"],
            p["val_ba"],
            p["head_val_ba"],
            p["drift"]["val"]["mean_cosine"],
            p["drift"]["val"]["mean_rel_l2"],
        )
        for p in points
    ]
    return [float(v) for v in np.mean(rows, axis=0)]


def _readout(screen: dict[str, Any]) -> str:
    rows = []
    for t in CHECKPOINTS:
        train, val, head, cosine, l2 = _readout_means(
            [screen["curves"][str(s)][str(t)] for s in SPLITS]
        )
        rows.append(
            f"{t:,} & {train:.2f} & {val:.2f} & {head:.2f} & {cosine:.4f} & {l2:.3f} \\\\"
        )
    header = "Step & Train BA & Val BA & Head val BA & Cosine & Rel.\\ $L_2$"
    return _tabular("rrrrrr", header, rows)


def _cost(screen: dict[str, Any]) -> str:
    cost = screen["cost"]
    rows = [
        f"{r['split']} & {r['draw']} & {r['stop']:,} & {r['train_seconds'] / 3600:.2f} & "
        f"{r['extract_seconds'] / 3600:.2f} & {r['seconds'] / 3600:.2f} & {r['peak_gpu_mb'] / 1024:.1f} \\\\"
        for r in cost["runs"]
    ]
    rows.append(f"\\midrule\nTotal & & & & & {cost['gpu_seconds'] / 3600:.2f} & \\\\")
    header = "Split & Draw & Steps & Train (h) & Extract (h) & Total (h) & Peak GB"
    return _tabular("rrrrrrr", header, rows)


def _confirmation(conf: dict[str, Any]) -> str:
    rows = [
        f"Frozen CE & {_ci(conf['ba']['ce:r100'])} & -- & -- \\\\",
        f"Frozen BS & {_ci(conf['ba']['bs:r100'])} & {_ci(conf['methods']['bs']['R'])} & "
        f"{_ci(conf['methods']['bs']['share'])} \\\\",
        f"LoRA + balanced MLR & {_ci(conf['ba']['lora:r100'])} & {_ci(conf['methods']['lora']['R'])} & "
        f"{_ci(conf['methods']['lora']['share'])} \\\\",
        f"\\midrule\nLoRA minus BS & {_ci(conf['lora_minus_bs'])} & & \\\\",
    ]
    return _tabular("lrrr", "Method & BA & $R$ & $R/D$", rows)


def _gain_figure(screen: dict[str, Any], path: Path) -> None:
    plt.switch_backend("Agg")
    figure, axis = plt.subplots(figsize=(5.2, 3.2))
    for split, color in zip(SPLITS, _SERIES):
        scores = screen["selection"]["scores"][str(split)]
        gains = [scores[str(t)] - scores[str(STEP0)] for t in _STEPS]
        axis.plot(
            _STEPS, gains, color=color, lw=2, marker="o", ms=6, label=f"Split {split}"
        )
        axis.annotate(
            f"Split {split}",
            (_STEPS[-1], gains[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=_INK,
        )
    axis.axhline(0.0, color=_MUTED, lw=1, ls=":")
    axis.axhline(STOP_MIN_GAIN_PP, color=_MUTED, lw=1, ls="--")
    axis.annotate(
        "required mean gain",
        (0, STOP_MIN_GAIN_PP),
        xytext=(2, 3),
        textcoords="offset points",
        fontsize=8,
        color=_MUTED,
    )
    axis.set_xticks(_STEPS)
    axis.set_xlabel(
        "LoRA optimizer steps (0 = pretrained features)", fontsize=9, color=_INK
    )
    axis.set_ylabel("Validation BA minus step 0 (pp)", fontsize=9, color=_INK)
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    axis.grid(axis="y", color=_GRID, lw=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def render(analysis: dict[str, Any], report_dir: Path) -> None:
    """Write ``tab_*.tex`` fragments and ``validation_gain.pdf``."""
    screen = analysis["screening"]
    _gain_figure(screen, report_dir / "validation_gain.pdf")
    parts = {
        "screening": _screening(screen),
        "readout": _readout(screen),
        "cost": _cost(screen),
    }
    if analysis["confirmation"] is not None:
        parts["confirmation"] = _confirmation(analysis["confirmation"])
    for name, text in parts.items():
        (report_dir / f"tab_{name}.tex").write_text(text, encoding="utf-8")

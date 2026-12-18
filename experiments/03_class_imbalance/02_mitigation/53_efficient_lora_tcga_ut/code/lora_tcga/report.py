"""LaTeX tables and the validation-curve figure of exp-53 from ``analysis.json``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from lora_tcga import CHECKPOINTS, SPLITS, STEP0

__all__ = ["render"]

_COLOR, _INK, _MUTED = "#257de0", "#191919", "#666666"


def _table(caption: str, label: str, spec: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        "\\begin{table}[htbp]\n\\centering\n\\small\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
        f"\\end{{tabular}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}"
    )


def _ci(block: dict[str, float], digits: int = 2) -> str:
    return f"{block['point']:.{digits}f} [{block['lower']:.{digits}f}, {block['upper']:.{digits}f}]"


def _name(step: int) -> str:
    return "Step 0" if step == STEP0 else f"A{step}"


def _screening_table(screen: dict[str, Any]) -> str:
    selection = screen["selection"]
    decision = selection["decision"]
    steps = (STEP0, *CHECKPOINTS)
    rows = []
    for s in SPLITS:
        scores = selection["scores"][str(s)]
        chosen = selection["selected"][str(s)]["step"]
        cells = " & ".join(f"{scores[str(t)]:.2f}" for t in steps)
        gain = decision["split_gain"][str(s)]
        rows.append(f"{s} & {cells} & {_name(chosen)} & {gain:+.2f} \\\\")
    verdict = "continue" if decision["passed"] else "stop"
    rows.append(
        f"\\midrule\n\\multicolumn{{7}}{{l}}{{Mean gain {decision['mean_gain']:+.2f} pp; positive splits "
        f"{decision['positive_splits']}/3; decision: {verdict}}} \\\\"
    )
    header = "Split & " + " & ".join(_name(t) for t in steps) + " & Selected & Gain"
    caption = (
        "Screening (draw 0, $\\rho=100$): validation patient-macro BA (\\%) of the balanced MLR readout. "
        "Step 0: pretrained features (exp-49 frozen BS, $s=1$); A$t$: recipe A after $t$ of 1,200 cosine steps. "
        "Gain: selected minus step 0. Continue iff mean gain $\\geq 1$ pp and positive in $\\geq 2$ splits."
    )
    return _table(caption, "tab:screening", "lrrrrlr", header, rows)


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


def _readout_table(screen: dict[str, Any]) -> str:
    rows = []
    for t in CHECKPOINTS:
        train, val, head, cosine, l2 = _readout_means(
            [screen["curves"][str(s)][str(t)] for s in SPLITS]
        )
        rows.append(
            f"A{t} & {train:.2f} & {val:.2f} & {head:.2f} & {cosine:.4f} & {l2:.3f} \\\\"
        )
    header = (
        "Checkpoint & Train BA & Val BA & Head val BA & Val cosine & Val rel. $L_2$"
    )
    caption = (
        "Training and validation BA (\\%) of the balanced MLR readout, validation BA of the LoRA CE head, and "
        "drift of validation embeddings from the pretrained cache; means over the three screening runs."
    )
    return _table(caption, "tab:readout", "lrrrrr", header, rows)


def _cost_table(screen: dict[str, Any]) -> str:
    cost = screen["cost"]
    rows = [
        f"{r['split']} & {r['draw']} & {r['stop']:,} & {r['train_seconds'] / 3600:.2f} & "
        f"{r['extract_seconds'] / 3600:.2f} & {r['seconds'] / 3600:.2f} & {r['peak_gpu_mb'] / 1024:.1f} \\\\"
        for r in cost["runs"]
    ]
    rows.append(
        f"\\midrule\n\\multicolumn{{5}}{{l}}{{Total, {cost['training_runs']} runs, {cost['restores']} restores}} "
        f"& {cost['gpu_seconds'] / 3600:.2f} & \\\\"
    )
    caption = (
        "Measured GPU cost per run (hours; process wall time includes model loading and image decoding). "
        f"Devices: {', '.join(cost['devices'])}."
    )
    header = "Split & Draw & Steps & Train & Extract & Total & Peak GB"
    return _table(caption, "tab:cost", "rrrrrrr", header, rows)


def _confirmation_table(conf: dict[str, Any]) -> str:
    rows = [
        f"Frozen CE & {_ci(conf['ba']['ce:r100'])} & -- & -- \\\\",
        f"Frozen BS & {_ci(conf['ba']['bs:r100'])} & {_ci(conf['methods']['bs']['R'])} & "
        f"{_ci(conf['methods']['bs']['share'])} \\\\",
        f"LoRA + balanced MLR & {_ci(conf['ba']['lora:r100'])} & {_ci(conf['methods']['lora']['R'])} & "
        f"{_ci(conf['methods']['lora']['share'])} \\\\",
    ]
    paired = conf["lora_minus_bs"]
    caption = (
        f"Confirmation at $\\rho=100$ (30 draws, 10,000 paired replicates): test BA (\\%), recovery $R$ of "
        f"$D={_ci(conf['D'])}$ pp and share $R/D$. LoRA minus BS: {_ci(paired)} pp "
        f"({paired['verdict'].replace('_', ' ')})."
    )
    return _table(
        caption, "tab:confirmation", "lrrr", "Method & BA & $R$ & $R/D$", rows
    )


def _curves(screen: dict[str, Any], path: Path) -> None:
    plt.switch_backend("Agg")
    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)
    selection = screen["selection"]
    for split, axis in zip(SPLITS, axes):
        scores = selection["scores"][str(split)]
        steps = (STEP0, *CHECKPOINTS)
        axis.plot(
            steps,
            [scores[str(t)] for t in steps],
            color=_COLOR,
            lw=2,
            marker="o",
            ms=6,
            label="Recipe A, balanced MLR",
        )
        axis.axhline(
            scores[str(STEP0)],
            color=_MUTED,
            lw=1,
            ls=":",
            label="Step 0 (pretrained, frozen BS)",
        )
        chosen = selection["selected"][str(split)]["step"]
        axis.set_title(
            f"Split {split}: selected {_name(chosen)}", fontsize=10, color=_INK
        )
        axis.set_xticks(steps)
        axis.set_xlabel("Optimizer steps", fontsize=9)
        axis.grid(axis="y", color="#e5e5e5", lw=0.6)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("Validation BA (%)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8
    )
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(path)
    plt.close(figure)


def render(analysis: dict[str, Any], report_dir: Path) -> None:
    """Write ``tables.tex`` and ``validation_curves.pdf``."""
    screen = analysis["screening"]
    _curves(screen, report_dir / "validation_curves.pdf")
    parts = [_screening_table(screen), _readout_table(screen), _cost_table(screen)]
    if analysis["confirmation"] is not None:
        parts.append(_confirmation_table(analysis["confirmation"]))
    (report_dir / "tables.tex").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

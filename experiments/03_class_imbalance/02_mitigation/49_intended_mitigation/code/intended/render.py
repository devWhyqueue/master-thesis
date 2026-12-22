"""Render ``report/results.tex`` mechanically from ``analysis.json``; no outcome prose is invented."""

from __future__ import annotations

from typing import Any

__all__ = ["render_results"]

_NAMES = {
    "bracs": "BRACS",
    "tcga_ut": "TCGA-UT",
    "la": "LA",
    "bs": "BS",
    "disalign": "DisAlign",
    "crt": "cRT",
    "gcl": "GCL",
    "gcl2": "GCL2",
    "cuda": "CUDA",
    "cuda_original": r"CUDA$^{\ddagger}$",
}
_GROUPS = (("la", "bs", "disalign"), ("crt", "gcl", "gcl2"), ("cuda", "cuda_original"))
_BOLD_COLUMNS = ("R", "share", "R_minus_G")
_MATERIAL = (
    r"$^{*}$ material (point estimate $\geq 1$ percentage point, lower bound $> 0$)."
)
_BASELINE_HEAD = (
    r"\begin{table}[t]\centering\small",
    r"\caption{Cross-entropy (CE) references: patient-macro balanced accuracy (BA, \%) for"
    r" logistic regression (LR), the reference of every contrast, and for the matched"
    r" AdamW head trained at CUDA's selected learning rate without augmentation."
    r" r1 and r100 denote class ratios $\rho=1$ and $\rho=100$. Damage"
    r" $D$ = BA(r1) $-$ BA(r100), with 95\,\% intervals; " + _MATERIAL + "}",
    r"\label{tab:baselines}",
    r"\begin{tabular}{lrrlrrl}\toprule",
    r"Dataset & LR r1 & LR r100 & $D$ & AdamW r1 & AdamW r100 & $D_\mathrm{AdamW}$ \\ \midrule",
)
_CONTRAST_HEAD = (
    r"\begin{table}[t]\centering\small",
    r"\caption{Recovery of the class-imbalance damage at $\rho=100$, with 95\,\% intervals."
    r" Contrasts are in percentage points of balanced accuracy; $R/D$ is the share of the"
    r" damage $D$ recovered. LA, BS and DisAlign use frozen features; cRT, GCL and GCL2"
    r" use LoRA; CUDA trains an AdamW head through the frozen encoder. Every method uses"
    r" the logistic-regression reference and its $D$."
    r" Bold: largest point estimate per dataset and column. "
    + _MATERIAL
    + r" $^{\dagger}$ zero by construction (equal class counts at $\rho=1$)."
    r" $^{\ddagger}$ original implementation (fixed check size, inclusive threshold, learning rate $10^{-4}$),"
    r" shown for comparison and excluded from bold.}",
    r"\label{tab:contrasts}",
    r"\begin{tabular}{@{}lllll@{}}\toprule",
    r" & Recovery & Share of damage & Balanced gain & Imbalance-specific \\",
    r"Method & $R$ & $R/D$ & $G$ & $R-G$ \\ \midrule",
)
_TAIL = "\\bottomrule\\end{tabular}\\end{table}\n"


def _cell(
    summary: dict[str, Any], *, bold: bool = False, mark_material: bool = True
) -> str:
    point = f"{summary['point']:.2f}"
    if bold:
        point = rf"\textbf{{{point}}}"
    material = mark_material and summary.get("verdict") == "material"
    mark = r"$^{*}$" if material else ""
    cell = f"{point} [{summary['lower']:.2f}, {summary['upper']:.2f}]{mark}"
    return cell.replace("-", "$-$")


def _row(method: str, block: dict[str, Any], best: dict[str, str]) -> str:
    g_cell = r"0$^{\dagger}$" if block.get("G_by_construction") else _cell(block["G"])
    cells = [
        _NAMES[method],
        _cell(block["R"], bold=best["R"] == method),
        _cell(block["share"], bold=best["share"] == method, mark_material=False),
        g_cell,
        _cell(block["R_minus_G"], bold=best["R_minus_G"] == method),
    ]
    return " & ".join(cells) + r" \\"


def _dataset_rows(dataset: str, analysis: dict[str, Any]) -> list[str]:
    methods = analysis["methods"]
    ranked = [m for m in methods if m != "cuda_original"]
    best = {
        column: max(ranked, key=lambda m, c=column: methods[m][c]["point"])
        for column in _BOLD_COLUMNS
    }
    damage = rf"$D={analysis['baseline']['D']['point']:.2f}$"
    rows = [rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{_NAMES[dataset]}}} ({damage})}} \\"]
    for index, group in enumerate(_GROUPS):
        if index:
            rows.append(r"\addlinespace[2pt]")
        rows.extend(_row(m, methods[m], best) for m in group)
    return rows


def _baseline_row(dataset: str, analysis: dict[str, Any]) -> str:
    base = analysis["baseline"]
    ba = base["ba"]
    cells = [
        _NAMES[dataset],
        f"{ba['ce:r1']['point']:.2f}",
        f"{ba['ce:r100']['point']:.2f}",
        _cell(base["D"]),
        f"{ba['ce_matched:r1']['point']:.2f}",
        f"{ba['ce_matched:r100']['point']:.2f}",
        _cell(analysis["cuda_secondary"]["D_matched"]),
    ]
    return " & ".join(cells) + r" \\"


def render_results(analysis: dict[str, Any]) -> str:
    """Baseline table (logistic and matched AdamW CE), the per-method contrasts and the CUDA table."""
    datasets = analysis["datasets"]
    baseline = [_baseline_row(d, datasets[d]) for d in datasets]
    rows: list[str] = []
    for index, dataset in enumerate(datasets):
        if index:
            rows.append(r"\midrule")
        rows.extend(_dataset_rows(dataset, datasets[dataset]))
    tables = [*_BASELINE_HEAD, *baseline, _TAIL, *_CONTRAST_HEAD, *rows, _TAIL]
    return "\n".join([*tables, *_cuda_table(datasets), _TAIL])


_CUDA_ROWS = (
    ("augmentation", "CUDA $-$ matched AdamW CE"),
    ("optimizer", "Matched AdamW CE $-$ LR CE"),
    ("implementation", "Corrected $-$ original CUDA"),
)
_CUDA_HEAD = (
    r"\begin{table}[t]\centering\small",
    r"\caption{Decomposition of CUDA's balanced-accuracy difference to the LR reference, in"
    r" percentage points with 95\,\% intervals. The matched AdamW CE shares CUDA's selected"
    r" learning rate, seeds and training path without augmentation. The last row compares"
    r" CUDA with balanced sampling (BS) at $\rho=100$. " + _MATERIAL + "}",
    r"\label{tab:cuda}",
    r"\begin{tabular}{@{}lll@{}}\toprule",
)


def _cuda_table(datasets: dict[str, Any]) -> list[str]:
    """Augmentation, optimizer and implementation contrasts of CUDA at both ratios, per dataset."""
    rows = [*_CUDA_HEAD, r"Contrast & $\rho=1$ & $\rho=100$ \\ \midrule"]
    for index, (dataset, analysis) in enumerate(datasets.items()):
        secondary = analysis["cuda_secondary"]
        if index:
            rows.append(r"\addlinespace[2pt]")
        rows.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{_NAMES[dataset]}}}}} \\")
        for key, label in _CUDA_ROWS:
            cells = [_cell(secondary[f"{key}_{arm}"]) for arm in ("r1", "r100")]
            rows.append(" & ".join([label, *cells]) + r" \\")
        rows.append(
            " & ".join(["CUDA $-$ BS", "", _cell(secondary["minus_bs_r100"])]) + r" \\"
        )
    return rows

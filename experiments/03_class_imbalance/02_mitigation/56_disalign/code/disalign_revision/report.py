"""``results.tex``: one tabular macro per table of ``analysis.json`` (captions live in the report)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from efficient_lora.report.tables import _ci

from gcl_bracs.report import _tabular

__all__ = ["render"]

_DATASETS = {"bracs": "BRACS", "tcga_ut": "TCGA-UT"}
_METHODS = {
    "original": "Original DisAlign",
    "ablation": "Higher learning rate",
    "revised": "Revised DisAlign",
}
_PAIRS = {
    "ablation_minus_original": "Higher learning rate $-$ original",
    "revised_minus_ablation": "Revised grid $-$ higher learning rate",
    "revised_minus_original": "Revised $-$ original",
    "revised_minus_bs": "Revised $-$ balanced sampling",
    "original_minus_bs": "Original $-$ balanced sampling",
}
_STRENGTHS = ("0.5", "1", "1.5", "2", "3", "4")

Rows = Callable[[dict[str, Any]], list[str]]


def _grouped(analysis: dict[str, Any], rows: Rows, columns: int) -> list[str]:
    lines: list[str] = []
    for key, name in _DATASETS.items():
        separator = "\\midrule\n" if lines else ""
        title = f"\\multicolumn{{{columns}}}{{l}}{{\\emph{{{name}}}}} \\\\"
        lines += [separator + title, *rows(analysis["datasets"][key])]
    return lines


def _ba(data: dict[str, Any]) -> list[str]:
    ba = data["ba"]
    rows = [
        f"Cross-entropy & {_ci(ba['ce:r1'])} & {_ci(ba['ce:r100'])} \\\\",
        f"Balanced sampling & = cross-entropy & {_ci(ba['bs:r100'])} \\\\",
    ]
    return rows + [
        f"{name} & {_ci(ba[f'{m}:r1'])} & {_ci(ba[f'{m}:r100'])} \\\\"
        for m, name in _METHODS.items()
    ]


def _recovery(data: dict[str, Any]) -> list[str]:
    total, share = _ci(data["bs"]["R"]), _ci(data["bs"]["share"])
    rows = [f"Balanced sampling & {total} & {share} & 0 & {total} & {share} \\\\"]
    keys = ("R", "share", "G", "R_minus_G", "specific_share")
    for m, name in _METHODS.items():
        cells = " & ".join(_ci(data["methods"][m][key]) for key in keys)
        rows.append(f"{name} & {cells} \\\\")
    return rows


def _paired(data: dict[str, Any]) -> list[str]:
    rows = []
    for key, name in _PAIRS.items():
        block = data["paired"][key]
        material = "yes" if block["verdict"] == "material" else "no"
        rows.append(f"{name} & {_ci(block)} & {material} \\\\")
    return rows


def _thirds(data: dict[str, Any]) -> list[str]:
    names = {"ce": "Cross-entropy", "bs": "Balanced sampling", **_METHODS}
    rows = []
    for m, name in names.items():
        t = data["thirds"][f"{m}:r100"]
        cells = f"{t['head']:.2f} & {t['body']:.2f} & {t['tail']:.2f}"
        rows.append(f"{name} & {cells} \\\\")
    return rows


def _strengths(data: dict[str, Any]) -> list[str]:
    rows = []
    for m, name in _METHODS.items():
        counts = data["selection_frequency"][m]
        cells = " & ".join(str(counts.get(g, "--")) for g in _STRENGTHS)
        rows.append(f"{name} & {cells} \\\\")
    return rows


_RECOVERY_HEADER = "Method & $R$ & $R/D$ & $G$ & $R-G$ & $(R-G)/D$"
_STRENGTH_HEADER = "Method & " + " & ".join(f"$\\gamma={g}$" for g in _STRENGTHS)
_TABLES: dict[str, tuple[str, str, Rows]] = {
    "BA": ("lrr", "Method & $\\rho=1$ & $\\rho=100$", _ba),
    "Recovery": ("lrrrrr", _RECOVERY_HEADER, _recovery),
    "Paired": ("lrl", "Contrast at $\\rho=100$ & Difference & Material", _paired),
    "Thirds": ("lrrr", "Method & Head & Middle & Tail", _thirds),
    "Strengths": ("l" + "r" * len(_STRENGTHS), _STRENGTH_HEADER, _strengths),
}


def render(analysis: dict[str, Any]) -> str:
    """One LaTeX macro per table, named after its content (for example ``TableBA``)."""
    return "".join(
        f"\\newcommand{{\\Table{name}}}{{%\n"
        + _tabular(spec, header, _grouped(analysis, rows, len(spec)))
        + "}\n"
        for name, (spec, header, rows) in _TABLES.items()
    )

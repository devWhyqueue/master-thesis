"""``results.tex``: one tabular macro per table (captions live in the report).

Test tables come from ``analysis.json``, validation tables from exp-49's stored diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pandas as pd

from efficient_lora.report.tables import _ci

from gcl_bracs.report import _tabular

from disalign_revision import DIAGNOSTICS, GRIDS
from disalign_revision.selection import diagnostic_scores, references

__all__ = ["render", "validation_summary"]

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

Rows = Callable[[Any], list[str]]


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
        deficit = block["point"] <= -1 and block["upper"] < 0
        material = "deficit" if deficit else "no"
        material = "gain" if block["verdict"] == "material" else material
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


def validation_summary(dataset: str) -> pd.DataFrame:
    """Per draw: CE penalty, weighted CE loss before calibration, and selected validation BA (%)."""
    frame = pd.read_csv(DIAGNOSTICS / "validation.csv").query("dataset == @dataset")
    scores = diagnostic_scores(dataset)
    summary = references(dataset).filter(["penalty", "ce", "bs"])
    best = frame.groupby(["split", "draw"])[["original", "lbfgs"]].max()
    unit = frame.query("gamma == 1").set_index(["split", "draw"])
    summary = summary.join(best).assign(loss=unit["initial_loss"])
    for grid, gammas in GRIDS.items():
        summary[grid] = scores.filter(list(gammas)).max(axis=1)
    return summary


def _validation() -> list[str]:
    names = {
        "ce": "Cross-entropy",
        "original": "Original DisAlign",
        "lbfgs": "L-BFGS, original grid",
        "ablation": "Higher learning rate",
        "revised": "Revised DisAlign",
        "bs": "Balanced sampling",
    }
    summaries = [validation_summary(key) for key in _DATASETS]
    return [
        f"{name} & " + " & ".join(f"{s[m].mean():.2f}" for s in summaries) + " \\\\"
        for m, name in names.items()
    ]


def _penalty(key: str) -> list[str]:
    rows = []
    for _, group in validation_summary(key).groupby("penalty"):
        exponent = round(math.log10(group["penalty"].iloc[0]))
        gains = [(group[m] - group["ce"]).mean() for m in ("original", "revised", "bs")]
        cells = " & ".join(f"{gain:.2f}" for gain in gains)
        loss = f"{group['loss'].mean():.4f}"
        rows.append(f"$10^{{{exponent}}}$ & {len(group)} & {loss} & {cells} \\\\")
    return rows


_PENALTY_HEADER = "$\\lambda$ & Draws & Loss & Original & Revised & Balanced sampling"
_RECOVERY_HEADER = "Method & $R$ & $R/D$ & $G$ & $R-G$ & $(R-G)/D$"
_STRENGTH_HEADER = "Method & " + " & ".join(f"$\\gamma={g}$" for g in _STRENGTHS)
_TABLES: dict[str, tuple[str, str, Rows]] = {
    "BA": ("lrr", "Method & $\\rho=1$ & $\\rho=100$", _ba),
    "Recovery": ("lrrrrr", _RECOVERY_HEADER, _recovery),
    "Paired": ("lrl", "Contrast at $\\rho=100$ & Difference & Material", _paired),
    "Thirds": ("lrrr", "Method & Head & Middle & Tail", _thirds),
    "Strengths": ("l" + "r" * len(_STRENGTHS), _STRENGTH_HEADER, _strengths),
}


def _macro(name: str, tabular: str) -> str:
    return f"\\newcommand{{\\Table{name}}}{{%\n{tabular}}}\n"


def render(analysis: dict[str, Any]) -> str:
    """One LaTeX macro per table, named after its content (for example ``TableBA``)."""
    tables = {
        name: _tabular(spec, header, _grouped(analysis, rows, len(spec)))
        for name, (spec, header, rows) in _TABLES.items()
    }
    header = "Method & " + " & ".join(_DATASETS.values())
    tables["Validation"] = _tabular("lrr", header, _validation())
    keys = {"datasets": {key: key for key in _DATASETS}}
    strata = _grouped(keys, _penalty, 6)
    tables["Penalty"] = _tabular("lrrrrr", _PENALTY_HEADER, strata)
    return "".join(_macro(name, table) for name, table in tables.items())

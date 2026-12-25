"""``results.tex``: one tabular macro per table of ``analysis.json`` (captions live in the report)."""

from __future__ import annotations

import re
from math import log10
from typing import Any

from breadth import LAMBDAS

from efficient_lora.report.tables import _ci

from oko_readout.report import Rows, _row, _table

from smote_readout import NEIGHBOURS

__all__ = ["render"]

_METHODS = {"ce": "Cross-entropy", "bs": "Balanced sampling", "smote": "SMOTE"}
_METRICS = {"nll": 3, "nll_ts": 3, "ece": 1, "ece_ts": 1}


def _ba(_: str, data: dict[str, Any]) -> list[str]:
    ba = data["ba"]
    balanced = {"ce": _ci(ba["ce:r1"])}
    return [
        _row(name, balanced.get(m, "= cross-entropy"), _ci(ba[f"{m}:r100"]))
        for m, name in _METHODS.items()
    ]


def _recovery(_: str, data: dict[str, Any]) -> list[str]:
    return [
        _row(_METHODS[m], _ci(data[m]["R"]), _ci(data[m]["share"]))
        for m in ("bs", "smote")
    ]


def _paired(_: str, data: dict[str, Any]) -> list[str]:
    return [_row("SMOTE $-$ balanced sampling", _ci(data["smote_minus_bs"]))]


def _thirds(_: str, data: dict[str, Any]) -> list[str]:
    rows = []
    for method, name in _METHODS.items():
        recall = data["thirds"][f"{method}:r100"]
        rows.append(_row(name, *(f"{recall[t]:.2f}" for t in ("head", "body", "tail"))))
    return rows


def _quality(_: str, data: dict[str, Any]) -> list[str]:
    quality = data["quality"]
    blocks = {name: quality["levels"][f"{m}:r100"] for m, name in _METHODS.items()}
    blocks["SMOTE $-$ cross-entropy"] = quality["smote_minus_ce"]
    return [
        _row(name, *(_ci(block[m], digits) for m, digits in _METRICS.items()))
        for name, block in blocks.items()
    ]


def _neighbours(_: str, data: dict[str, Any]) -> list[str]:
    chosen = data["fits"]["k"]
    return [_row("Draws", *(str(chosen.get(str(k), 0)) for k in NEIGHBOURS))]


def _penalties(_: str, data: dict[str, Any]) -> list[str]:
    chosen = data["fits"]["lambda"]
    return [_row("Draws", *(str(chosen.get(f"{v:g}", 0)) for v in LAMBDAS))]


_TABLES: dict[str, tuple[list[str], Rows]] = {
    "BA": (["Method", "$\\rho=1$", "$\\rho=100$"], _ba),
    "Recovery": (["Method", "$R$", "$R/D$"], _recovery),
    "Paired": (["Contrast", "$\\rho=100$"], _paired),
    "Thirds": (["Method", "Frequent", "Middle", "Rare"], _thirds),
    "Quality": (["Method", "NLL", "Scaled NLL", "ECE", "Scaled ECE"], _quality),
    "Neighbours": (["Selected", *(f"$k={k}$" for k in NEIGHBOURS)], _neighbours),
    "Penalties": (
        ["Selected", *(f"$10^{{{log10(v):.0f}}}$" for v in LAMBDAS)],
        _penalties,
    ),
}


def render(analysis: dict[str, Any]) -> str:
    """One LaTeX macro per table, named after its content (for example ``TableBA``)."""
    text = "".join(
        f"\\newcommand{{\\Table{name}}}{{%\n{_table(analysis, header, rows)}}}\n"
        for name, (header, rows) in _TABLES.items()
    )
    return re.sub(r"(?<=[ \[])-(?=\d)", "$-$", text)

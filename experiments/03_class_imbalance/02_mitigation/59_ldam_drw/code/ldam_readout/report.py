"""``results.tex``: one tabular macro per table of ``analysis.json`` (captions live in the report)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from efficient_lora.report.tables import _ci

from oko_readout.report import Rows, _row, _table

from ldam_readout import CONTROL, METHOD, PROTOCOL

__all__ = ["render"]

_METHODS = {
    "ce": "Cross-entropy",
    "bs": "Balanced sampling",
    CONTROL: "Cosine cross-entropy",
    METHOD: "LDAM-DRW",
}
_ARMS = {"r1": "$\\rho=1$", "r100": "$\\rho=100$"}
_METRICS = {"nll": 3, "nll_ts": 3, "ece": 1, "ece_ts": 1}
_STARTS = sorted(PROTOCOL["screen"]["starts"] + PROTOCOL["screen"]["described_starts"])


def _ba(_: str, data: dict[str, Any]) -> list[str]:
    ba = {**data["ba"], "bs:r1": data["ba"]["ce:r1"]}
    return [
        _row(name, *(_ci(ba[f"{method}:{arm}"]) for arm in _ARMS))
        for method, name in _METHODS.items()
    ]


def _recovery(_: str, data: dict[str, Any]) -> list[str]:
    total, share = _ci(data["bs"]["R"]), _ci(data["bs"]["share"])
    keys = ("R", "share", "G", "R_minus_G", "specific_share")
    return [
        _row(_METHODS["bs"], total, share, "0", total, share),
        _row(_METHODS[METHOD], *(_ci(data[METHOD][key]) for key in keys)),
    ]


def _paired(_: str, data: dict[str, Any]) -> list[str]:
    control, difference = data["control"], data["paired"][f"{METHOD}_minus_bs"]
    names = {
        "loss": "LDAM-DRW $-$ cosine cross-entropy",
        "head": "Cosine cross-entropy $-$ cross-entropy",
    }
    return [
        _row("LDAM-DRW $-$ balanced sampling", "--", _ci(difference)),
        *(
            _row(name, *(_ci(control[f"{key}:{arm}"]) for arm in _ARMS))
            for key, name in names.items()
        ),
    ]


def _thirds(_: str, data: dict[str, Any]) -> list[str]:
    rows = []
    for method, name in _METHODS.items():
        recall = data["thirds"][f"{method}:r100"]
        rows.append(_row(name, *(f"{recall[t]:.2f}" for t in ("head", "body", "tail"))))
    return rows


def _quality(_: str, data: dict[str, Any]) -> list[str]:
    levels = data["quality"]["levels"]
    blocks = {_METHODS[m]: levels[f"{m}:r100"] for m in ("ce", "bs", METHOD)}
    blocks["LDAM-DRW $-$ CE"] = data["quality"][f"{METHOD}_minus_ce"]
    return [
        _row(name, *(_ci(block[m], digits) for m, digits in _METRICS.items()))
        for name, block in blocks.items()
    ]


def _knobs(_: str, data: dict[str, Any]) -> list[str]:
    rows = []
    for arm, name in _ARMS.items():
        fits = data["fits"][f"{METHOD}:{arm}"]
        cells = (
            str(fits[knob]["counts"].get(f"{value:g}", 0))
            for knob in ("max_m", "lr")
            for value in PROTOCOL[knob]
        )
        rows.append(_row(name, *cells))
    return rows


def _screen(_: str, data: dict[str, Any]) -> list[str]:
    scores = data["screen"]["validation_ba"]
    rows = []
    for factor in (1, PROTOCOL["screen"]["budget_factor"]):
        keys = [f"start{start:g}_x{factor}" for start in _STARTS]
        cells = (f"{np.mean(scores[k]):.2f}" if k in scores else "--" for k in keys)
        rows.append(_row(f"${factor}\\times$", *cells))
    return rows


_KNOB_HEADER = [
    *(f"${v:g}$" for v in PROTOCOL["max_m"]),
    *(f"${1000 * v:g}$" for v in PROTOCOL["lr"]),
]
_TABLES: dict[str, tuple[list[str], Rows]] = {
    "BA": (["Method", *_ARMS.values()], _ba),
    "Recovery": (["Method", "$R$", "$R/D$", "$G$", "$R-G$", "$(R-G)/D$"], _recovery),
    "Paired": (["Contrast", *_ARMS.values()], _paired),
    "Thirds": (["Method", "Frequent", "Middle", "Rare"], _thirds),
    "Quality": (["Method", "NLL", "Scaled NLL", "ECE", "Scaled ECE"], _quality),
    "Knobs": (["Ratio", *_KNOB_HEADER], _knobs),
    "Screen": (["Updates", *(f"$T_0={s:g}$" for s in _STARTS)], _screen),
}


_KNOB_SPAN = (
    "\\toprule\n & \\multicolumn{7}{c}{Largest margin $m$}"
    " & \\multicolumn{7}{c}{Learning rate ($\\times 10^{-3}$)} \\\\\n"
    "\\cmidrule(lr){2-8}\\cmidrule(lr){9-15}\n"
)


def render(analysis: dict[str, Any]) -> str:
    """One LaTeX macro per table, named after its content (for example ``TableBA``)."""
    tables = {
        name: _table(analysis, header, rows) for name, (header, rows) in _TABLES.items()
    }
    tables["Knobs"] = tables["Knobs"].replace("\\toprule\n", _KNOB_SPAN)
    text = "".join(
        f"\\newcommand{{\\Table{name}}}{{%\n{table}}}\n"
        for name, table in tables.items()
    )
    return re.sub(r"(?<=[ \[])-(?=\d)", "$-$", text)

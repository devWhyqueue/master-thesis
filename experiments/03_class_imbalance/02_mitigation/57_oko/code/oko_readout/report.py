"""``results.tex``: one tabular macro per table of ``analysis.json`` (captions live in the report)."""

from __future__ import annotations

from collections.abc import Callable
from math import log10
from typing import Any

from breadth import LAMBDAS

from efficient_lora.report.tables import _ci

from gcl_bracs.report import _tabular

from oko_readout import ODD_COUNTS, SCREENS

__all__ = ["render"]

_DATASETS = {"bracs": "BRACS", "tcga_ut": "TCGA-UT"}
_METHODS = {"ce": "Cross-entropy", "bs": "Balanced sampling", "oko": "OKO"}
_ARMS = {"r1": "$\\rho=1$", "r100": "$\\rho=100$"}
_METRICS = ("nll", "nll_ts", "ece", "ece_ts")
_MULTIPLIERS = sorted({m for s in SCREENS.values() for m in s["multipliers"]})
_ALL_ODD_COUNTS = sorted(set().union(*ODD_COUNTS.values()))

Rows = Callable[[str, dict[str, Any]], list[str]]


def _row(*cells: str) -> str:
    return " & ".join(cells) + " \\\\"


def _ba(_: str, data: dict[str, Any]) -> list[str]:
    ba = data["ba"]
    return [
        _row(_METHODS["ce"], _ci(ba["ce:r1"]), _ci(ba["ce:r100"])),
        _row(_METHODS["bs"], "= cross-entropy", _ci(ba["bs:r100"])),
        _row(_METHODS["oko"], _ci(ba["oko:r1"]), _ci(ba["oko:r100"])),
    ]


def _recovery(_: str, data: dict[str, Any]) -> list[str]:
    total, share = _ci(data["bs"]["R"]), _ci(data["bs"]["share"])
    keys = ("R", "share", "G", "R_minus_G", "specific_share")
    return [
        _row(_METHODS["bs"], total, share, "0", total, share),
        _row(_METHODS["oko"], *(_ci(data["oko"][key]) for key in keys)),
    ]


def _paired(_: str, data: dict[str, Any]) -> list[str]:
    paired = data["paired"]
    cells = (_ci(paired[k]) for k in ("oko_minus_bs", "oko_minus_bs_specific"))
    return [_row("OKO $-$ balanced sampling", *cells)]


def _thirds(_: str, data: dict[str, Any]) -> list[str]:
    rows = []
    for method, name in _METHODS.items():
        recall = data["thirds"][f"{method}:r100"]
        rows.append(_row(name, *(f"{recall[t]:.2f}" for t in ("head", "body", "tail"))))
    return rows


def _quality(_: str, data: dict[str, Any]) -> list[str]:
    quality = data["quality"]
    blocks = {name: quality["levels"][f"{m}:r100"] for m, name in _METHODS.items()}
    blocks["OKO $-$ cross-entropy"] = quality["oko_minus_ce"]
    return [
        _row(name, *(_ci(block[metric], 3) for metric in _METRICS))
        for name, block in blocks.items()
    ]


def _odd_counts(dataset: str, data: dict[str, Any]) -> list[str]:
    rows = []
    for arm, name in _ARMS.items():
        chosen, grid = data["fits"][arm]["k"], ODD_COUNTS[dataset]
        cells = (
            str(chosen.get(str(k), 0)) if k in grid else "--" for k in _ALL_ODD_COUNTS
        )
        rows.append(_row(name, *cells))
    return rows


def _penalties(_: str, data: dict[str, Any]) -> list[str]:
    return [
        _row(name, *(str(data["fits"][a]["lambda"].get(f"{v:g}", 0)) for v in LAMBDAS))
        for a, name in _ARMS.items()
    ]


def _set_count(_: str, data: dict[str, Any]) -> list[str]:
    return [
        _row(k, *(f"{by[str(m)]:.2f}" if str(m) in by else "--" for m in _MULTIPLIERS))
        for k, by in data["set_count"]["validation_ba"].items()
    ]


_TABLES: dict[str, tuple[list[str], Rows]] = {
    "BA": (["Method", *_ARMS.values()], _ba),
    "Recovery": (["Method", "$R$", "$R/D$", "$G$", "$R-G$", "$(R-G)/D$"], _recovery),
    "Paired": (["Contrast", "$\\rho=100$", "$R-G$"], _paired),
    "Thirds": (["Method", "Head", "Middle", "Tail"], _thirds),
    "Quality": (["Method", "NLL", "Scaled NLL", "ECE", "Scaled ECE"], _quality),
    "OddCounts": (["Ratio", *(f"$k={k}$" for k in _ALL_ODD_COUNTS)], _odd_counts),
    "Penalties": (
        ["Ratio", *(f"$10^{{{log10(v):.0f}}}$" for v in LAMBDAS)],
        _penalties,
    ),
    "SetCount": (["$k$", *(f"$M={m}$" for m in _MULTIPLIERS)], _set_count),
}


def _table(analysis: dict[str, Any], header: list[str], rows: Rows) -> str:
    lines: list[str] = []
    for key, name in _DATASETS.items():
        separator = "\\midrule\n" if lines else ""
        title = f"\\multicolumn{{{len(header)}}}{{l}}{{\\emph{{{name}}}}} \\\\"
        lines += [separator + title, *rows(key, analysis["datasets"][key])]
    return _tabular("l" + "r" * (len(header) - 1), " & ".join(header), lines)


def render(analysis: dict[str, Any]) -> str:
    """One LaTeX macro per table, named after its content (for example ``TableBA``)."""
    return "".join(
        f"\\newcommand{{\\Table{name}}}{{%\n{_table(analysis, header, rows)}}}\n"
        for name, (header, rows) in _TABLES.items()
    )

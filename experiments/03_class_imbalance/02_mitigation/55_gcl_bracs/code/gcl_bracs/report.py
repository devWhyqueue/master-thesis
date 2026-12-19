"""Tabular fragments of ``analysis.json`` (captions live in ``results.tex``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from efficient_lora.report.tables import _ci

__all__ = ["render"]

_NAMES = {"gcl2": "Original GCL", "gcl": "Revised GCL"}


def _tabular(spec: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n"
        "\\bottomrule\n\\end{tabular}\n"
    )


def _ba(analysis: dict[str, Any]) -> str:
    ba = analysis["ba"]
    rows = [f"Frozen CE & {_ci(ba['ce:r1'])} & {_ci(ba['ce:r100'])} \\\\"]
    rows.append(f"Frozen BS & = CE & {_ci(ba['bs:r100'])} \\\\")
    rows += [
        f"{name} & {_ci(ba[f'{m}:r1'])} & {_ci(ba[f'{m}:r100'])} \\\\"
        for m, name in _NAMES.items()
    ]
    return _tabular("lrr", "Method & $\\rho=1$ & $\\rho=100$", rows)


def _recovery(analysis: dict[str, Any]) -> str:
    bs = analysis["bs"]
    rows = [
        f"Frozen BS & {_ci(bs['R'])} & {_ci(bs['share'])} & 0 & {_ci(bs['R'])} \\\\"
    ]
    for m, name in _NAMES.items():
        b = analysis[m]
        rows.append(
            f"{name} & {_ci(b['R'])} & {_ci(b['share'])} & {_ci(b['G'])} & "
            f"{_ci(b['R_minus_G'])} \\\\"
        )
    return _tabular("lrrrr", "Method & $R$ & $R/D$ & $G$ & $R-G$", rows)


def _paired(analysis: dict[str, Any]) -> str:
    p = analysis["paired"]
    rows = [
        f"Revised $-$ original GCL & {_ci(p['gcl_minus_gcl2:r1'])} & "
        f"{_ci(p['gcl_minus_gcl2:r100'])} & {_ci(p['gcl_minus_gcl2:specific'])} \\\\",
        f"Revised GCL $-$ BS & {_ci(analysis['gcl']['G'])} & "
        f"{_ci(p['gcl_minus_bs:r100'])} & {_ci(p['gcl_minus_bs:specific'])} \\\\",
        f"Original GCL $-$ BS & {_ci(analysis['gcl2']['G'])} & "
        f"{_ci(p['gcl2_minus_bs:r100'])} & \\\\",
    ]
    return _tabular("lrrr", "Contrast & $\\rho=1$ & $\\rho=100$ & $R-G$", rows)


def _thirds(analysis: dict[str, Any]) -> str:
    names = {"ce": "Frozen CE", "bs": "Frozen BS", **_NAMES}
    rows = []
    for m, name in names.items():
        t = analysis["thirds"][f"{m}:r100"]
        rows.append(
            f"{name} & {t['head']:.2f} & {t['body']:.2f} & {t['tail']:.2f} \\\\"
        )
    return _tabular("lrrr", "Method & Head & Middle & Tail", rows)


def _reproduction(analysis: dict[str, Any]) -> str:
    rep = analysis["reproduction"]
    rows = [
        f"{s} & {d} & {ref:.2f} & {found:.2f} & {diff:+.2f} \\\\"
        for (s, d), ref, found, diff in zip(
            rep["allocations"], rep["reference"], rep["found"], rep["differences"]
        )
    ]
    rows.append(
        f"\\midrule\nMean & & {rep['reference_mean']:.2f} & {rep['found_mean']:.2f} & "
        f"{rep['mean_difference']:+.2f} \\\\"
    )
    return _tabular("rrrrr", "Split & Draw & Diagnostic & Refit & Difference", rows)


def render(analysis: dict[str, Any], report_dir: Path) -> None:
    """Write the ``tab_*.tex`` fragments."""
    parts = {
        "ba": _ba(analysis),
        "recovery": _recovery(analysis),
        "paired": _paired(analysis),
        "thirds": _thirds(analysis),
        "reproduction": _reproduction(analysis),
    }
    for name, text in parts.items():
        (report_dir / f"tab_{name}.tex").write_text(text, encoding="utf-8")

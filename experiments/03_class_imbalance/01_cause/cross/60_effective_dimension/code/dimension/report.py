"""Figures and ``results.tex`` of the report, from both ``analysis_<name>.json`` files."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from dimension import REPORT_DIR

__all__ = ["render"]

DATASETS = {"bracs": "BRACS", "tcga_ut": "TCGA-UT"}
TUNED, LOW, REFERENCE = "#2563a8", "#b85c00", "#717171"
STYLE = {
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
}

Analysis = dict[str, Any]


def _ci(block: dict[str, float], digits: int = 2) -> str:
    values = (block[key] for key in ("point", "ci_2_5", "ci_97_5"))
    point, lower, upper = (f"{value:.{digits}f}" for value in values)
    return f"{point} [{lower}, {upper}]".replace("-", "$-$")


def _row(*cells: str) -> str:
    return " & ".join(cells) + " \\\\"


def _tabular(spec: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n"
        "\\bottomrule\n\\end{tabular}\n"
    )


def _curve_points(data: Analysis) -> list[tuple[str, Analysis]]:
    """Learning curve by increasing size; the JSON file orders its keys as strings."""
    return sorted(data["curve"].items(), key=lambda item: int(item[0]))


def _line(ax: Axes, x: list[int], blocks: list[dict[str, float]], **style: Any) -> None:
    """One curve with its 95 % interval."""
    ax.plot(x, [b["point"] for b in blocks], marker="o", markersize=4, **style)
    lower, upper = ([b[key] for b in blocks] for key in ("ci_2_5", "ci_97_5"))
    ax.fill_between(x, lower, upper, color=style["color"], alpha=0.15, linewidth=0)


def _components_panel(ax: Axes, data: Analysis) -> None:
    ks = sorted(map(int, data["components"]))
    full = _curve_points(data)[-1][1]["tuned"]["point"]
    blocks = [data["components"][str(k)]["tuned"] for k in ks]
    _line(ax, ks, blocks, color=TUNED, label="Top $k$ components")
    ax.axhline(full, color=REFERENCE, linestyle="--", label="All 2,560 features")
    rank = data["spectrum"]["pooled_rank"]["mean"]
    ax.axvline(rank, color=LOW, linestyle=":", label="Effective rank")
    ax.set_xlabel("Number of principal components $k$")


def _curve_panel(ax: Axes, data: Analysis) -> None:
    curve = [point for _, point in _curve_points(data)]
    patches = [point["patches"] for point in curve]
    _line(ax, patches, [p["tuned"] for p in curve], color=TUNED, label="Tuned penalty")
    low = [p["low"] for p in curve]
    _line(ax, patches, low, color=LOW, label="Almost no penalty")
    ax.axvline(data["dimension"], color=REFERENCE, linestyle=":", label="$N=d$")
    chance = 100 / data["classes"]
    ax.axhline(chance, color=REFERENCE, linestyle="--", label="Chance")
    ax.set_xlabel("Training patches $N$")


def _figure(
    path: Path, analyses: dict[str, Analysis], panel: Callable[[Axes, Analysis], None]
) -> None:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), layout="constrained")
        for ax, (key, name) in zip(axes, DATASETS.items()):
            panel(ax, analyses[key])
            ax.set(title=name, xscale="log", ylabel="Balanced accuracy (%)")
            ax.set_ylim(bottom=0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels))
        fig.savefig(path)
        plt.close(fig)


def _spectrum(name: str, data: Analysis) -> list[str]:
    spectrum = data["spectrum"]
    scopes = {
        "All classes": (spectrum["pooled_rank"]["mean"], "pooled_components"),
        "Within one class": (spectrum["within_rank"], "within_components"),
    }
    return [
        _row(name, scope, f"{rank:.1f}", *(f"{v:.0f}" for v in spectrum[key].values()))
        for scope, (rank, key) in scopes.items()
    ]


def _components(analyses: dict[str, Analysis]) -> list[str]:
    lost = [analyses[key]["low_dimensional"]["lost"] for key in DATASETS]
    return [
        _row(k, *(_ci(block[k]) for block in lost)) for k in sorted(lost[0], key=int)
    ]


def _curve(name: str, data: Analysis) -> list[str]:
    estimates = ("tuned", "low", "tuned_minus_low")
    return [
        _row(name, size, f"{point['patches']:,}", *(_ci(point[e]) for e in estimates))
        for size, point in _curve_points(data)
    ]


def _rarest(name: str, data: Analysis) -> list[str]:
    arms = {"$\\rho=1$": "rarest_class_balanced", "$\\rho=100$": "rarest_class"}
    chance = f"{100 / data['classes']:.1f}"
    rows = []
    for arm, key in arms.items():
        rare = data[key]
        recall, auroc = _ci(rare["recall"]), _ci(rare["auroc"])
        rows.append(_row(name, arm, f"{rare['patches']:,}", recall, chance, auroc))
    return rows


def _by_dataset(
    analyses: dict[str, Analysis], rows: Callable[[str, Analysis], list[str]]
) -> list[str]:
    bracs, tcga = (rows(name, analyses[key]) for key, name in DATASETS.items())
    return [*bracs, "\\midrule", *tcga]


def _tables(analyses: dict[str, Analysis]) -> dict[str, str]:
    """The tabular of every table; captions live in the report."""
    return {
        "Spectrum": _tabular(
            "llrrrr",
            "Dataset & Patches & Effective rank & 90\\% & 95\\% & 99\\%",
            _by_dataset(analyses, _spectrum),
        ),
        "Components": _tabular(
            "rll", " & ".join(["$k$", *DATASETS.values()]), _components(analyses)
        ),
        "Curve": _tabular(
            "lrrlll",
            "Dataset & Patients & Patches & Tuned & Almost none & Difference",
            _by_dataset(analyses, _curve),
        ),
        "Rarest": _tabular(
            "llrlrl",
            "Dataset & Ratio & Patches & Recall (\\%) & Chance (\\%) & AUROC",
            _by_dataset(analyses, _rarest),
        ),
    }


def render(report_dir: Path = REPORT_DIR) -> Path:
    """Write both figures and one tabular macro per table."""
    analyses = {
        key: json.loads((report_dir / f"analysis_{key}.json").read_text("utf-8"))
        for key in DATASETS
    }
    _figure(report_dir / "components.pdf", analyses, _components_panel)
    _figure(report_dir / "learning_curve.pdf", analyses, _curve_panel)
    tables = _tables(analyses)
    path = report_dir / "results.tex"
    macros = (f"\\newcommand{{\\Table{k}}}{{%\n{v}}}\n" for k, v in tables.items())
    path.write_text("".join(macros), encoding="utf-8", newline="\n")
    return path

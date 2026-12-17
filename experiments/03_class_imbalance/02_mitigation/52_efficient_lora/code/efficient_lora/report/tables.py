"""LaTeX tables of the pilot (validation only, cost) and of the confirmation (test bootstrap)."""

from __future__ import annotations

from typing import Any

import numpy as np

from efficient_lora import CHECKPOINTS, GATE_DRAWS, RECIPES

__all__ = ["confirmation_tables", "pilot_tables", "projected_seconds"]

_SPLITS = (0, 1, 2)
_PER_SPLIT_CONFIRM = 20 - 1 - len(GATE_DRAWS)


def _table(caption: str, label: str, spec: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        "\\begin{table}[htbp]\n\\centering\n\\small\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
        f"\\end{{tabular}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}"
    )


def _ci(block: dict[str, float], digits: int = 2) -> str:
    return f"{block['point']:.{digits}f} [{block['lower']:.{digits}f}, {block['upper']:.{digits}f}]"


def _screening(pilot: dict[str, Any]) -> str:
    rows = []
    for s in _SPLITS:
        scores = pilot["selection"]["scores"][str(s)]
        chosen = pilot["selection"]["selected"][str(s)]
        diagnostic = pilot["selection"]["diagnostic"][str(s)]
        cells = [f"{scores[f'{r}{t}']:.2f}" for r in RECIPES for t in CHECKPOINTS]
        refs = [
            f"{diagnostic['original_lora_mlr']:.2f}",
            f"{diagnostic['pretrained_mlr']:.2f}",
        ]
        rows.append(
            f"{s} & "
            + " & ".join(cells + refs)
            + f" & {chosen['recipe']}{chosen['step']} \\\\"
        )
    header = (
        "Split & "
        + " & ".join(f"{r}{t}" for r in RECIPES for t in CHECKPOINTS)
        + " & Orig. & Pretr. & Selected"
    )
    caption = (
        "Screening (draw 0, $\\rho=100$): validation patient-macro BA (\\%) of the balanced MLR readout per "
        "recipe and checkpoint. Orig.: original LoRA CE embeddings, same readout; Pretr.: frozen Virchow2, same "
        "readout (diagnostic, not a candidate)."
    )
    return _table(caption, "tab:screening", "l" + "r" * 9 + "l", header, rows)


def _split_mean(points: list[dict[str, Any]]) -> dict[str, float]:
    keys = ("train_ba", "val_ba", "head_val_ba")
    means = {k: float(np.mean([p[k] for p in points])) for k in keys}
    for k in ("mean_cosine", "mean_rel_l2"):
        means[k] = float(np.mean([p["drift"]["val"][k] for p in points]))
    return means


def _readout(pilot: dict[str, Any]) -> str:
    rows = []
    for r in RECIPES:
        for t in CHECKPOINTS:
            m = _split_mean([pilot["curves"][f"{s}_{r}"][str(t)] for s in _SPLITS])
            rows.append(
                f"{r} & {t} & {m['train_ba']:.2f} & {m['val_ba']:.2f} & {m['head_val_ba']:.2f} & "
                f"{m['mean_cosine']:.4f} & {m['mean_rel_l2']:.3f} \\\\"
            )
    ref = pilot["reference_r100"]
    rows.append(
        f"\\midrule\nOrig. & 600 & {ref['train_ba']:.2f} & {ref['val_ba']:.2f} & -- & {ref['drift_val_cosine']:.4f} & -- \\\\"
    )
    header = (
        "Recipe & Step & Train BA & Val BA & Head val BA & Val cosine & Val rel. $L_2$"
    )
    caption = (
        "Training versus validation BA (\\%) of the balanced MLR readout, the LoRA CE head's own validation BA, "
        "and drift of validation embeddings from the pretrained cache (mean cosine, mean relative $L_2$); "
        "means over the three draw-0 screening runs ($\\rho=100$). Orig.: original LoRA, draws 0--2."
    )
    return _table(caption, "tab:readout", "llrrrrr", header, rows)


def _gate(gate: dict[str, Any]) -> str:
    rows = []
    for s in _SPLITS:
        cells = [gate["draws"][f"{s}_{d}"] for d in GATE_DRAWS]
        text = " & ".join(f"{c['new']:.2f} & {c['ref']:.2f}" for c in cells)
        rows.append(f"{s} & {text} & {gate['split_gain'][str(s)]:+.2f} \\\\")
    verdict = "passed" if gate["passed"] else "failed"
    rows.append(
        f"\\midrule\n\\multicolumn{{6}}{{l}}{{Mean gain {gate['mean_gain']:+.2f} pp; positive splits "
        f"{gate['positive_splits']}/3; gate {verdict}}} \\\\"
    )
    header = "Split & New, d1 & Orig., d1 & New, d2 & Orig., d2 & Mean gain"
    caption = (
        "Advancement gate (draws 1 and 2, $\\rho=100$): validation BA (\\%) of each split's locked recipe and of "
        "the original LoRA embeddings with the same balanced MLR readout. Pass: mean gain $\\geq 1$ pp over the "
        "six draws and a positive split mean in at least two of three splits."
    )
    return _table(caption, "tab:gate", "lrrrrr", header, rows)


def _phase(run: dict[str, Any]) -> str:
    if len(run["save_steps"]) > 1:
        return "Screening"
    return (
        "Gate" if run["arm"] == "r100" and run["draw"] in GATE_DRAWS else "Confirmation"
    )


def projected_seconds(pilot: dict[str, Any]) -> float:
    """Upper-bound confirmation GPU seconds from screening rates (screening extracts three checkpoints, not one)."""
    screen = [r for r in pilot["cost"]["runs"] if _phase(r) == "Screening"]
    per_step = float(np.mean([r["train_seconds"] / r["stop"] for r in screen]))
    overhead = float(np.mean([r["seconds"] - r["train_seconds"] for r in screen]))
    steps = [pilot["selection"]["selected"][str(s)]["step"] for s in _SPLITS]
    return float(_PER_SPLIT_CONFIRM * sum(overhead + per_step * t for t in steps))


def _cost(pilot: dict[str, Any]) -> str:
    cost = pilot["cost"]
    runs = cost["runs"]
    restore_seconds = cost["gpu_seconds"] - sum(r["seconds"] for r in runs)
    rows = []
    for phase in ("Screening", "Gate", "Confirmation"):
        part = [r for r in runs if _phase(r) == phase]
        extra = restore_seconds if phase == "Confirmation" else 0.0
        hours = (sum(r["seconds"] for r in part) + extra) / 3600
        rows.append(
            f"{phase} & {len(part)} & {sum(r['stop'] for r in part):,} & {hours:.2f} \\\\"
        )
    rows.append(
        f"\\midrule\nTotal & {cost['training_runs']} & {cost['optimizer_steps']:,} & {cost['gpu_seconds'] / 3600:.2f} \\\\"
    )
    caption = (
        "Measured GPU cost per stage (wall time of each GPU job's process, including model loading, image decoding "
        f"and feature extraction; confirmation includes {cost['restores']} test extractions from stored adapters). "
        f"Training takes {cost['train_seconds_per_step']:.2f} s per step; loading, decoding and extraction "
        f"{cost['overhead_seconds_per_run']:.0f} s per run. Screening rates projected at most "
        f"{projected_seconds(pilot) / 3600:.2f} h for the remaining {3 * _PER_SPLIT_CONFIRM} confirmation runs. "
        f"Budget: 63 runs, 9,450 steps. Devices: {', '.join(cost['devices'])}."
    )
    return _table(caption, "tab:cost", "lrrr", "Stage & Runs & Steps & GPU hours", rows)


def pilot_tables(pilot: dict[str, Any]) -> list[str]:
    """Screening, readout diagnostics, gate (if evaluated) and cost tables."""
    parts = [_screening(pilot), _readout(pilot)]
    if pilot["gate"] is not None:
        parts.append(_gate(pilot["gate"]))
    return parts + [_cost(pilot)]


_NAMES = {
    "ce": "Frozen CE",
    "bs": "Frozen BS",
    "ref": "Original LoRA, MLR",
    "lora": "Efficient LoRA, MLR",
}


def _ba(conf: dict[str, Any]) -> str:
    rows = []
    for key, name in _NAMES.items():
        r1 = conf["ba"].get(f"{key}:r1") or conf["ba"]["ce:r1"]
        thirds = conf["thirds"][f"{key}:r100"]
        rows.append(
            f"{name} & {_ci(r1)} & {_ci(conf['ba'][f'{key}:r100'])} & "
            f"{thirds['head']:.1f} & {thirds['body']:.1f} & {thirds['tail']:.1f} \\\\"
        )
    caption = (
        "Test patient-macro BA (\\%, 95\\% paired bootstrap interval, 30 draws) and head/middle/tail recall (\\%) "
        "at $\\rho=100$. Frozen BS at $\\rho=1$ equals frozen CE (uniform weights)."
    )
    return _table(
        caption,
        "tab:ba",
        "lrrrrr",
        "Representation, readout & $\\rho=1$ & $\\rho=100$ & Head & Middle & Tail",
        rows,
    )


def _recovery(conf: dict[str, Any]) -> str:
    rows = []
    for key in ("ref", "lora", "bs"):
        m = conf["methods"][key]
        g = "0 (constr.)" if key == "bs" else _ci(m["G"])
        rg = _ci(m["R"]) if key == "bs" else _ci(m["R_minus_G"])
        rows.append(
            f"{_NAMES[key]} & {_ci(m['R'])} & {_ci(m['share'])} & {g} & {rg} \\\\"
        )
    caption = (
        f"Recovery $R$ of the frozen-CE damage $D={_ci(conf['D'])}$ pp, share $R/D$, balanced gain $G$ and "
        "imbalance-specific recovery $R-G$ (pp, 95\\% intervals)."
    )
    return _table(
        caption, "tab:recovery", "lrrrr", "Method & $R$ & $R/D$ & $G$ & $R-G$", rows
    )


def _paired(conf: dict[str, Any]) -> str:
    names = {
        "lora_minus_ref:r100": "Efficient minus original LoRA, $\\rho=100$",
        "lora_minus_ref:r1": "Efficient minus original LoRA, $\\rho=1$",
        "lora_minus_bs:r100": "Efficient LoRA minus frozen BS, $\\rho=100$",
        "lora_minus_bs:r1": "Efficient LoRA minus frozen BS, $\\rho=1$",
    }
    rows = [
        f"{name} & {_ci(conf['paired'][k])} & {conf['paired'][k]['verdict'].replace('_', ' ')} \\\\"
        for k, name in names.items()
    ]
    caption = "Paired test contrasts (pp). Material: point $\\geq 1$ pp and lower bound $> 0$."
    return _table(caption, "tab:paired", "lrl", "Contrast & Difference & Verdict", rows)


def _train_val(conf: dict[str, Any]) -> str:
    rows = [
        f"{_NAMES[label.split(':')[0]]}, $\\rho={label.split(':r')[1]}$ & {v['train_ba']:.2f} & {v['val_ba']:.2f} \\\\"
        for label, v in conf["train_val"].items()
    ]
    drift = conf["drift_lora"]
    caption = (
        "Mean training and validation BA (\\%) of the selected readouts over 30 draws. Efficient-LoRA drift from "
        f"the pretrained cache: validation cosine {drift['val_mean_cosine']:.4f}, relative $L_2$ "
        f"{drift['val_mean_rel_l2']:.3f}; original LoRA validation cosine {conf['drift_ref']['r100']['drift_val_cosine']:.4f} "
        f"($\\rho=100$)."
    )
    return _table(
        caption, "tab:trainval", "lrr", "Readout, ratio & Train BA & Val BA", rows
    )


def confirmation_tables(conf: dict[str, Any]) -> list[str]:
    """BA, recovery, paired contrasts and training-versus-validation tables of the confirmation."""
    return [_ba(conf), _recovery(conf), _paired(conf), _train_val(conf)]

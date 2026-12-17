"""Analysis and rendering: pilot summary always, confirmation only after a passed gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from imbalance_benchmark.common import write_json

from efficient_lora import REPORT_DIR
from efficient_lora.report.confirm import confirmation
from efficient_lora.report.pilot import pilot
from efficient_lora.report.render import render_report

__all__ = ["run_analyze"]


def run_analyze(config: dict[str, Any], report_dir: Path = REPORT_DIR) -> Path:
    """Write ``analysis.json`` and render the report's results section and figure."""
    analysis: dict[str, Any] = {"pilot": pilot(config), "confirmation": None}
    gate = analysis["pilot"]["gate"]
    if gate is not None and gate["passed"]:
        analysis["confirmation"] = confirmation(config)
    write_json(report_dir / "analysis.json", analysis)
    render_report(analysis, report_dir)
    return report_dir / "analysis.json"

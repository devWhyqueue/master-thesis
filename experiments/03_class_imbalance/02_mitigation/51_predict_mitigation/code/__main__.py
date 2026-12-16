"""Run the transfer-prediction study locally from its study directory."""

import json
from dataclasses import asdict
from pathlib import Path

import yaml

from transfer_prediction.figure import render
from transfer_prediction.prediction import analyze
from transfer_prediction.simulation import Protocol, simulate


def main() -> None:
    """Rebuild the results and figures from the fixed protocol."""
    study = Path(__file__).resolve().parents[1]
    config = study / "configs" / "toy.yaml"
    protocol = Protocol(**yaml.safe_load(config.read_text(encoding="utf-8")))
    rows = simulate(protocol)
    analysis = analyze(rows, protocol)
    report = study / "report"
    report.mkdir(exist_ok=True)
    data = {"protocol": asdict(protocol), **analysis, "populations": rows}
    (report / "analysis.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    render(analysis["relevance"]["conditions"], protocol, report)


if __name__ == "__main__":
    main()

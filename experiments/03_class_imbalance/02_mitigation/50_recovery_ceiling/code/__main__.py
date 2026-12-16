"""Run the matched-world experiment locally from its study directory."""

import json
from dataclasses import asdict
from pathlib import Path

import yaml

from matched_worlds.experiment import Protocol, simulate
from matched_worlds.figure import render


def main() -> None:
    """Rebuild the results and figures from the fixed protocol."""
    study = Path(__file__).resolve().parents[1]
    config = study / "configs" / "toy.yaml"
    protocol = Protocol(**yaml.safe_load(config.read_text(encoding="utf-8")))
    results = simulate(protocol)
    report = study / "report"
    report.mkdir(exist_ok=True)
    data = {"protocol": asdict(protocol), "results": results}
    (report / "analysis.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    render(results, report)


if __name__ == "__main__":
    main()

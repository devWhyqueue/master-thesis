"""Render and submit one exp-52 SLURM array on the Hydra login node (stdlib only).

Example: python3 -P jobs/submit.py --kind train --indices 0-5 \
    --args 'train --phase screen --task-index $SLURM_ARRAY_TASK_ID'
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXPERIMENT = Path(
    "/home/yannik.qu/master-thesis/experiments/03_class_imbalance/02_mitigation/52_efficient_lora"
)
CONTAINER = "/home/yannik.qu/master-thesis/experiments/environment.sif"
TILES = (
    "/home/space/datasets-sqfs/bracs-roi-tiles.sqfs:/tmp/bracs_roi_tiles:image-src=/"
)
RESOURCES = {
    "train": ("gpu-2h", 1, "40gb|80gb|h100|h200|blackwell", 8, "96G"),
    "mlr": ("cpu-2h", 0, None, 16, "64G"),
    "reference": ("cpu-2h", 0, None, 16, "64G"),
    "analyze": ("cpu-5h", 0, None, 8, "64G"),
}


def _header(kind: str, indices: str) -> list[str]:
    partition, _, _, cpus, memory = RESOURCES[kind]
    logs = EXPERIMENT / "outputs" / "logs"
    options = {
        "job-name": f"e52_{kind}",
        "partition": partition,
        "cpus-per-task": cpus,
        "mem": memory,
        "array": indices,
        "output": f"{logs}/{kind}-%A-%a.log",
    }
    return ["#!/bin/bash", *(f"#SBATCH --{k}={v}" for k, v in options.items())]


def render(kind: str, indices: str, args: str, dependency: str | None) -> str:
    """The sbatch script of one array."""
    _, gpus, constraint, _, _ = RESOURCES[kind]
    lines = _header(kind, indices)
    if gpus:
        lines += [f"#SBATCH --gpus={gpus}", f'#SBATCH --constraint="{constraint}"']
    if dependency:
        lines.append(f"#SBATCH --dependency={dependency}")
    binds = (
        f"-B {TILES} -B /home/space:/home/space:ro"
        if gpus
        else "-B /home/space:/home/space:ro"
    )
    lines += [
        "set -eu",
        f"cd {EXPERIMENT}",
        "export APPTAINERENV_HF_HUB_OFFLINE=1",
        f"/usr/bin/apptainer exec {'--nv ' if gpus else ''}{binds} {CONTAINER} "
        f"python3 -u code --config configs/bracs.yaml {args}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Parse, render, save a copy under outputs/jobs, and submit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=sorted(RESOURCES))
    parser.add_argument("--indices", required=True)
    parser.add_argument("--args", required=True)
    parser.add_argument("--dependency")
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    script = render(options.kind, options.indices, options.args, options.dependency)
    (EXPERIMENT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    if options.dry_run:
        sys.stdout.write(script)
        return
    job = subprocess.run(
        ["sbatch", "--parsable"],
        input=script,
        text=True,
        capture_output=True,
        check=True,
    )
    job_id = job.stdout.strip()
    jobs = EXPERIMENT / "outputs" / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    (jobs / f"{options.kind}-{job_id}.sbatch").write_text(script, encoding="utf-8")
    sys.stdout.write(f"{job_id}\n")


if __name__ == "__main__":
    main()

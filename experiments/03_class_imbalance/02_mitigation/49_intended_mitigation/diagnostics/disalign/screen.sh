#!/bin/bash
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_OPENBLAS_NUM_THREADS=2
export APPTAINERENV_MKL_NUM_THREADS=2
export APPTAINERENV_OMP_NUM_THREADS=2
flags=()
if [[ -n "${SLURM_JOB_GPUS:-}" ]]; then
    flags+=(--nv)
fi
apptainer exec "${flags[@]}" -B /home/space:/home/space:ro ../../../environment.sif \
    python3 -u "$1/screen.py" "$@"

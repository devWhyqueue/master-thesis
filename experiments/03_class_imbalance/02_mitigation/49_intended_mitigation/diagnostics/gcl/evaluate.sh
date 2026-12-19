#!/bin/bash
#SBATCH --job-name=gcl-eval
#SBATCH --partition=cpu-2h
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
set -eu
if [[ ${2:-} == pool ]]; then
    index=pool
else
    index=$SLURM_ARRAY_TASK_ID
fi
draw=0
mode=()
script=evaluate.py
if [[ ${2:-} == archive ]]; then
    draw=$((index / 3))
    index=$((index % 3))
    mode=(--archive)
elif [[ ${2:-} == pool ]]; then
    script=fidelity.py
elif [[ ${2:-} == fidelity ]]; then
    script=fidelity.py
    draw=$((1 + index / 3))
    index=$((index % 3))
elif [[ ${2:-} == confirm ]]; then
    draw=$((1 + index / 3))
    index=$((index % 3))
    mode=(--confirm)
fi
if [[ $index != pool ]]; then
    mode+=(--draw "$draw")
fi
export APPTAINERENV_PYTHONPATH="$PWD/../52_efficient_lora/code"
export APPTAINERENV_OMP_NUM_THREADS=1
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
/usr/bin/apptainer exec -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u "$1/$script" "$index" "$1" "${mode[@]}"

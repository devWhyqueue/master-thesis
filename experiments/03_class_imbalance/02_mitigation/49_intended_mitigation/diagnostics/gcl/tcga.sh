#!/bin/bash
#SBATCH --job-name=gcl-tcga
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/../52_efficient_lora/code"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=4
gpu=()
if [[ "$2" == bracs || "$2" == tcga ]]; then
    gpu=(--nv -B /home/space/datasets-sqfs/tcga-ut/patch.sqfs:/mnt/tcga-ut:image-src=/)
fi
/usr/bin/apptainer exec "${gpu[@]}" -B /home/space:/home/space:ro \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u "$1/tcga.py" "$1" "$SLURM_ARRAY_TASK_ID" "$2"

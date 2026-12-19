#!/bin/bash
#SBATCH --job-name=gcl-screen
#SBATCH --partition=gpu-2h
#SBATCH --gpus=1
#SBATCH --constraint="80gb|h100|h200|blackwell"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/../52_efficient_lora/code"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=4
/usr/bin/apptainer exec --nv -B /home/space:/home/space:ro \
    -B /home/space/datasets-sqfs/bracs-roi-tiles.sqfs:/tmp/bracs_roi_tiles:image-src=/ \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u "$1/screen.py" "$SLURM_ARRAY_TASK_ID" "$1" --draw "$2"

#!/bin/bash
#SBATCH --job-name=cuda-screen
#SBATCH --partition=gpu-2h
#SBATCH --gpus=1
#SBATCH --constraint="40gb|80gb|h100|h200|blackwell"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=4
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
dataset=$2
if [[ "$dataset" == bracs ]]; then
    mount=/home/space/datasets-sqfs/bracs-roi-tiles.sqfs:/tmp/bracs_roi_tiles:image-src=/
else
    mount=/home/space/datasets-sqfs/tcga-ut/patch.sqfs:/mnt/tcga-ut:image-src=/
fi
/usr/bin/apptainer exec --nv -B /home/space:/home/space:ro -B "$mount" \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u "diagnostics/cuda/$3.py" "$1" "$dataset" "$SLURM_ARRAY_TASK_ID"

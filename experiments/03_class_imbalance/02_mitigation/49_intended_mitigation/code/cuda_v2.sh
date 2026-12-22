#!/bin/bash
# Corrected CUDA (cuda-v2) array task. Usage from the exp-49 directory:
#   sbatch -p <partition> --array=<indices> -o logs/cuda-v2/<name>-%A_%a.log code/cuda_v2.sh <dataset> <cuda2|cuda2x|matched>
# cuda2 indices 0-239 = (arm, split, draw, rate), cuda2x 0-29 = r1 lr 3e-5 by split * 10 + draw,
# matched indices 0-29 = split * 10 + draw.
#SBATCH --job-name=exp49-cuda2
#SBATCH --gpus=1
#SBATCH --constraint="40gb|80gb|h100|h200|blackwell"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eu
export APPTAINERENV_PYTHONPATH="$PWD/code"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=4
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
dataset=$1
stage=$2
if [[ "$dataset" == bracs ]]; then
    mount=/home/space/datasets-sqfs/bracs-roi-tiles.sqfs:/tmp/bracs_roi_tiles:image-src=/
else
    mount=/home/space/datasets-sqfs/tcga-ut/patch.sqfs:/mnt/tcga-ut:image-src=/
fi
if [[ "$stage" == cuda2* ]]; then index=--task-index; else index=--shard-index; fi
/usr/bin/apptainer exec --nv -B /home/space:/home/space:ro -B "$mount" \
    "$HOME/master-thesis/experiments/environment.sif" \
    python3 -u code --config "configs/$dataset.yaml" fit --stage "$stage" "$index" "$SLURM_ARRAY_TASK_ID"

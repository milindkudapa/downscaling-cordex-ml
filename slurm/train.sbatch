#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --job-name=ds_train
#SBATCH --output=/burg-archive/home/mck2199/climate-downscaling/logs/%x_%j.out
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|a40"
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mck2199@columbia.edu
# One GPU training job (12 h max on `short`; train.py saves last.pt and the same command resumes).
# Usage: sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality,STAGE=mean[,EXTRA="--steps 1000"] slurm/train.sbatch
#        chained 12 h jobs: slurm/chain.sh NZ ESD_pseudo_reality flow 4
set -eu
cd /burg-archive/home/mck2199/climate-downscaling
source .venv/bin/activate
echo "JOB=$SLURM_JOB_ID NODE=$(hostname) DOMAIN=$DOMAIN EXP=$EXP STAGE=$STAGE EXTRA=${EXTRA:-} START=$(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python scripts/train.py --domain "$DOMAIN" --experiment "$EXP" --stage "$STAGE" --hours 11.5 ${EXTRA:-}
echo "END=$(date)"

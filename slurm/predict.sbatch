#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --job-name=ds_predict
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
# Ensemble prediction for every test file of one domain/experiment (10 members x 32 Heun steps).
# Usage: sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality[,EXTRA="--val"] slurm/predict.sbatch
set -eu
cd /burg-archive/home/mck2199/climate-downscaling
source .venv/bin/activate
echo "JOB=$SLURM_JOB_ID NODE=$(hostname) DOMAIN=$DOMAIN EXP=$EXP EXTRA=${EXTRA:-} START=$(date)"
python scripts/predict.py --domain "$DOMAIN" --experiment "$EXP" ${EXTRA:-}
echo "END=$(date)"

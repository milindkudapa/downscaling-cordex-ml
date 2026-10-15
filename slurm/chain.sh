#!/bin/bash
# Submit N chained 12 h training jobs; each resumes from last.pt. Usage: slurm/chain.sh NZ ESD_pseudo_reality flow 4
# Optional: AFTER=<jobid> (start after that job succeeds), EXTRA="--steps 120000" (passed to train.py).
set -eu
DOMAIN=$1; EXP=$2; STAGE=$3; N=${4:-3}; DEP=${AFTER:+--dependency=afterok:$AFTER}
for i in $(seq 1 "$N"); do
  JID=$(sbatch --parsable $DEP --job-name="ds_${STAGE}_${DOMAIN}" \
        --export=ALL,DOMAIN="$DOMAIN",EXP="$EXP",STAGE="$STAGE",EXTRA="${EXTRA:-}" \
        /burg-archive/home/mck2199/climate-downscaling/slurm/train.sbatch)
  echo "submitted $JID ($i/$N)"
  DEP="--dependency=afterany:$JID"
done

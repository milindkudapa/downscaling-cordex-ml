#!/bin/bash
# Whole wind study for one region of scripts/regions.py: downloads -> assemble -> SLURM chain (train, predict, score,
# compare with Sup3rCC). Usage: slurm/wind_region.sh NY      (CPU + network part runs here, ~3 h; GPU part is queued)
set -u
DOM=${1:?region key from scripts/regions.py}
cd /burg-archive/home/mck2199/climate-downscaling || exit 1
export WIND_DOMAIN=$DOM
P=.venv/bin/python
L=logs/${DOM}
SFX=$([ "$DOM" = US ] || echo "_$DOM")
( $P scripts/build_wind_data.py > ${L}_build.log 2>&1 && $P scripts/fetch_asos_wind.py > ${L}_asos.log 2>&1 ) &
$P scripts/fetch_sup3rcc_wind.py > ${L}_sup3rcc.log 2>&1 &
$P scripts/fetch_era5_taiesm1.py --source taiesm1 > ${L}_taiesm1.log 2>&1 &
$P scripts/fetch_era5_taiesm1.py --source wb2 > ${L}_wb2.log 2>&1 &
wait
echo "downloads done $(date)"
tail -2 ${L}_build.log; tail -1 ${L}_asos.log; tail -1 ${L}_sup3rcc.log
echo "taiesm1 vars: $(ls data/raw/era5-wind/cache${SFX}/taiesm1_*.nc | wc -l)  era5 years: $(ls data/raw/era5-wind/cache${SFX}/era5_*.nc | wc -l)"
[ -f data/raw/conus404-wind/${DOM}_domain/test/historical/target/u10_v10_ws10_CONUS404_2000-2019.nc ] \
  && [ -f data/raw/sup3rcc/ws10_taiesm1_2000-2019${SFX}.nc ] || { echo "INPUTS MISSING"; exit 1; }
$P scripts/build_era5_wind.py > ${L}_build_era5.log 2>&1 || { echo BUILD FAILED; tail -15 ${L}_build_era5.log; exit 1; }
tail -19 ${L}_build_era5.log | cut -c1-130

export CDB_ROOT=data/raw/era5-wind
E="--export=ALL,DOMAIN=$DOM,EXP=wind_era5"; Q="--partition=short,burst --requeue"
SUB=data/submissions/resflow_xfit/${DOM}_Domain/wind_era5/historical
M=$(sbatch --parsable $Q --job-name=${DOM}_mean $E,STAGE=mean slurm/train.sbatch)
F0=$(sbatch --parsable $Q --job-name=${DOM}_fold0 $E,STAGE=mean,EXTRA="--fold 0" slurm/train.sbatch)
F1=$(sbatch --parsable $Q --job-name=${DOM}_fold1 --dependency=afterany:$F0 $E,STAGE=mean,EXTRA="--fold 1" slurm/train.sbatch)
F2=$(sbatch --parsable $Q --job-name=${DOM}_fold2 --dependency=afterany:$F1 $E,STAGE=mean,EXTRA="--fold 2" slurm/train.sbatch)
FL=$(sbatch --parsable $Q --job-name=${DOM}_flow --dependency=afterok:$M:$F2 $E,STAGE=flow,EXTRA="--out data/runs/$DOM/wind_era5/flow_xfit" slurm/train.sbatch)
P1=$(sbatch --parsable $Q --job-name=${DOM}_pred_era5 --dependency=afterok:$FL $E,EXTRA="--flow flow_xfit --only reanalysis" slurm/predict.sbatch)
P2=$(sbatch --parsable $Q --job-name=${DOM}_pred_gcm --dependency=afterok:$FL $E,EXTRA="--flow flow_xfit --only imperfect" slurm/predict.sbatch)
S=$(sbatch --parsable --account=glab $Q --time=02:00:00 --cpus-per-task=8 --mem=64G --job-name=${DOM}_score --dependency=afterok:$P1 \
    --output=logs/%x_%j.out --wrap "cd $PWD && $P scripts/evaluate.py --pred $SUB/reanalysis/Predictions_u10_v10_ws10_ERA5_2000-2019.nc --truth data/raw/era5-wind/${DOM}_domain/test/historical/target/u10_v10_ws10_CONUS404_2000-2019.nc")
C=$(sbatch --parsable --account=glab $Q --time=02:00:00 --cpus-per-task=8 --mem=96G --job-name=${DOM}_compare --dependency=afterok:$S:$P2 \
    --output=logs/%x_%j.out --export=ALL,OMP_NUM_THREADS=8 --wrap "cd $PWD && $P scripts/compare_sup3rcc.py")
echo "chain: mean=$M folds=$F0,$F1,$F2 flow=$FL pred_era5=$P1 pred_gcm=$P2 score=$S compare=$C" | tee data/wind_${DOM}_chain_ids.txt

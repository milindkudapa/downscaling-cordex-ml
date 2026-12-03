# climate-downscaling

Generative climate downscaling on **CORDEX-ML-Bench**: a deterministic U-Net for the conditional mean plus a
flow-matching model for the residual (the two-stage model of `notes/ClimateDownscaling_ML.pdf`, Sec. 3; CorrDiff-style
split, flow matching instead of diffusion because it is the same code with a straight path and fewer sampling steps).

## Benchmark

CORDEX-ML-Bench (Rampal et al. 2026, [arXiv:2606.29172](https://arxiv.org/abs/2606.29172); data
[10.5281/zenodo.20985924](https://doi.org/10.5281/zenodo.20985924), CC-BY-4.0; code
[WCRP-CORDEX/ml-benchmark](https://github.com/WCRP-CORDEX/ml-benchmark)).

| domain | RCM | train GCM | transfer GCM | target grid |
|---|---|---|---|---|
| NZ | CCAM | ACCESS-CM2 | EC-Earth3 | 128x128 at 0.11 deg, regular lat/lon |
| SA | CCAM | ACCESS-CM2 | NorESM2-MM | 128x128 at 0.10 deg, regular lat/lon |
| ALPS | ALADIN63 | CNRM-CM5 | MPI-ESM-LR | 128x128 at 0.11 deg, Lambert (y, x) |

- Predictors: 15 daily fields `{q,t,u,v,z}_{500,700,850}` on a 16x16 grid at 2 deg (perfect = coarsened RCM; imperfect = raw GCM, test only), plus orography on the target grid.
- Targets: daily `pr` (mm/day) and `tasmax` (K). 365-day calendar.
- Experiments: `ESD_pseudo_reality` (train 1961-1980) and `Emulator_hist_future` (train 1961-1980 + 2080-2099). Test periods 1981-2000, 2041-2060, 2080-2099, with targets for both GCMs under `test/<period>/target/` (the June 2026 Zenodo release ships them), so every official test can be scored locally. Checkpoint selection uses held-out training years (last two of each block by default).
- Submission format: one NetCDF per test predictor file, both variables, a `member` dimension of 10 for generative models. `scripts/predict.py` writes exactly that layout.

## Model

`x` (15x16x16) -> `Conditioner`: predictors bilinearly resampled onto the target pixels via their lat/lon (`grid_sample`) + orography, and the flattened coarse field as a global context vector fed to every U-Net block.

1. mean: `mu = UNet(cond, ctx)`, masked MSE in normalised space (pr: log1p then z-score; tasmax: z-score). ~9M params at `--base 32`.
2. residual: `r = (y - mu) / res_std`, flow matching `r_t = (1-t) z + t r`, velocity `UNet([r_t, cond, mu], ctx, t)`, EMA 0.999, Heun sampler. ~35M params at `--base 64`.

Official evaluation code is vendored in `downscaling/bench_eval/` (MIT); `scripts/evaluate.py` adds fair CRPS, spread and ensemble-mean RMSE.

## Setup

```bash
uv sync                     # venv lives on scratch (.venv is a symlink), torch cu128 wheels, uv cache on scratch
.venv/bin/python tests/test_smoke.py   # synthetic end-to-end run on CPU, ~1 min
```

Data: `data -> /burg/glab/users/mck2199/climate-downscaling` (scratch). `data/raw/cordex-ml-bench/<DOMAIN>_domain/` is the unzipped Zenodo archive, `data/raw/cordex-ml-bench/templates/` the official coordinate templates, `data/runs/` checkpoints, `data/submissions/` prediction files.

## Run (GPU jobs only through SLURM; this login/compute node has no GPU)

```bash
sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality,STAGE=mean slurm/train.sbatch        # 20k steps, ~1 h on an A40
for k in 0 1 2; do sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality,STAGE=mean,EXTRA="--fold $k" slurm/train.sbatch; done  # cross-fitting nets
sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality,STAGE=flow slurm/train.sbatch        # 40k steps, ~5 h (slurm/chain.sh chains 12 h jobs for longer runs)
sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality,EXTRA="--only historical/predictors/perfect/ACCESS-CM2" slurm/predict.sbatch   # primary test (~2 h)
.venv/bin/python scripts/evaluate.py \
    --pred data/submissions/resflow/NZ_Domain/ESD_pseudo_reality/historical/perfect/Predictions_pr_tasmax_ACCESS-CM2_1981-2000.nc \
    --truth data/raw/cordex-ml-bench/NZ_domain/test/historical/target/pr_tasmax_ACCESS-CM2_1981-2000.nc
sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality slurm/predict.sbatch                # all 12 test files -> submission layout (~1 day)
```

`python scripts/train.py -h` lists the knobs (`--steps --lr --base --batch --val-years --eval-every`). Logs: `logs/` (SLURM) and `data/runs/<domain>/<experiment>/<stage>/log.jsonl`.

## Results (ESD_pseudo_reality, test historical/perfect ACCESS-CM2 1981-2000)

Numbers as in the paper's per-region scorecards (`sqrt(mean(map**2))` over the domain, dB**2 for RALSD); reference
rows are the NZ cross-validation column of Figs. 11-12 of the paper.

| model | pr RMSE | pr mean | pr SDII | pr Rx1day | pr RALSD | tasmax RMSE | tasmax mean | tasmax TXx | tasmax RALSD |
|---|---|---|---|---|---|---|---|---|---|
| ours, mean U-Net only (`detmean`, best.pt step 4000) | 5.78 | 1.00 | 2.99 | 33.4 | 28.2 | 1.01 | 0.29 | 0.82 | 22.6 |
| ours, mean + flow residual (`resflow`, 10 members, flow best.pt step 18k, not cross-fitted) | 5.54 | 0.19 | 0.57 | 9.07 | 0.34 | 0.91 | 0.18 | 0.45 | 0.08 |
| ours, cross-fitted flow (`resflow_xfit`, 10 members, flow best.pt step 26k) | 5.46 | 0.28 | 0.65 | 9.69 | 0.28 | 0.87 | 0.16 | 0.39 | 0.01 |
| DetUNet (paper) | 6.35 | 0.64 | 2.03 | 23.6 | 17.5 | 0.93 | 0.27 | 0.83 | 0.68 |
| FlowMatching-v1 (paper) | 6.14 | 0.49 | 1.06 | 13.2 | 2.95 | 0.99 | 0.28 | 0.62 | 0.17 |
| RCMGEM-mv-orog (paper, top ranked) | 5.58 | 0.14 | 0.34 | 7.97 | 0.32 | 0.85 | 0.15 | 0.34 | 0.10 |

Same for SA (test historical/perfect ACCESS-CM2 1981-2000; references from the SA column):

| model | pr RMSE | pr mean | pr SDII | pr Rx1day | pr RALSD | tasmax RMSE | tasmax mean | tasmax TXx | tasmax RALSD |
|---|---|---|---|---|---|---|---|---|---|
| ours, mean U-Net only (`detmean`, best.pt step 6000) | 8.47 | 1.25 | 4.06 | 60.7 | 355 | 1.40 | 0.35 | 0.80 | 41.3 |
| ours, cross-fitted flow (`resflow_xfit`, 10 members) | 8.36 | 0.25 | 0.68 | 17.9 | 0.67 | 1.29 | 0.20 | 0.65 | 0.02 |
| DetUNet (paper) | 9.24 | 0.87 | 3.21 | 48.2 | 279 | 1.54 | 0.23 | 0.85 | 2.69 |
| FlowMatching-v1 (paper) | 9.25 | 0.74 | 2.09 | 25.6 | 0.76 | 1.40 | 0.32 | 0.59 | 0.08 |
| RCMGEM-mv-orog (paper, top ranked) | 8.64 | 0.43 | 1.87 | 31.9 | 4.01 | 1.29 | 0.11 | 0.34 | 0.02 |

Same for ALPS (test historical/perfect CNRM-CM5 1981-2000; references from the ALPS column):

| model | pr RMSE | pr mean | pr SDII | pr Rx1day | pr RALSD | tasmax RMSE | tasmax mean | tasmax TXx | tasmax RALSD |
|---|---|---|---|---|---|---|---|---|---|
| ours, mean U-Net only (`detmean`, best.pt step 14000) | 3.94 | 0.56 | 1.62 | 12.0 | 13.5 | 1.42 | 0.23 | 0.91 | 30.7 |
| ours, cross-fitted flow (`resflow_xfit`, 10 members) | 3.72 | 0.18 | 0.36 | 5.48 | 0.21 | 1.29 | 0.17 | 0.42 | 0.04 |
| DetUNet (paper) | 4.59 | 0.66 | 1.43 | 10.7 | 72.5 | 1.37 | 0.32 | 1.08 | 13.1 |
| FlowMatching-v1 (paper) | 4.37 | 0.48 | 1.15 | 12.2 | 0.43 | 1.46 | 0.48 | 0.73 | 1.35 |
| RCMGEM-mv-orog (paper, top ranked) | 3.74 | 0.16 | 0.42 | 6.29 | 0.09 | 1.26 | 0.11 | 0.42 | 0.03 |

Calibration check of the flow stage (NZ, step-18k EMA checkpoint, 40 days, 8 members x 16 steps; `scratch calib_check.py`):
on held-out 1979-80 days the ensemble fixes the spectra (tasmax RALSD 26.6 -> 0.10, pr 34 -> 1.05), the dry bias
(-0.73 -> -0.15 mm/day) and the extremes (pr p99 20 -> 30 vs 33 observed), but it is under-dispersed: spread/skill 0.72
(pr) and 0.53 (tasmax), rank-histogram tails 0.17/0.16 and 0.19/0.27 (ideal 0.11). On training days spread/skill is
0.93/0.87. The flow model learns residuals of the days the mean net overfits. The flow net overfits as well: val CRPS
is best at step 18k and degrades steadily afterwards (val flow-matching loss 0.34 at 18k, 0.69 at 50k, while the
training loss falls from 0.29 to 0.16), hence the 40k-step default; `best.pt` keeps the EMA weights at the best val CRPS. Fix: cross-fitting. `train.py --stage mean
--fold k` (k = 0..2) trains three extra mean nets, each without the years with `year % 3 == k`; the flow stage then
builds its training residuals from the net that did not see each day's year (`mean_fold*/best.pt` picked up
automatically), while validation and prediction keep the full mean net.

Notes on the deterministic row: the mean net overfits (train MSE 0.007 vs val 0.20 at 60k steps; val loss is best at
step 4000, which `best.pt` keeps). Its pr bias is a dry bias everywhere (domain mean -0.9 mm/day, down to -6 over the
Southern Alps): the MSE-in-log-space mean under-predicts the mean. The tasmax RALSD is dominated by the 26 wavenumber
bins above 64 (the corners of the 2-D spectrum), where the target has a noise floor the smooth mean lacks; below k=64
the spectra agree within 2 dB. Both should be fixed by the sampled residuals, which is the point of the flow stage.

## Wind over the US (CONUS404) and Sup3rCC

The benchmark has no wind target, so `scripts/build_wind_data.py` builds one in the same layout from CONUS404 (USGS
HyTEST zarr, anonymous): a 128x128 box at 4 km over the southern Great Plains (centre 37.0N 100.0W), targets `u10`,
`v10`, `ws10` (daily-mean 10 m components and speed, m/s) from the hourly fields, six daily surface predictors
(`u10 v10 t2 q2 psfc pblh`) block-averaged to 16x16 at 100 km, train 1980-1999, test 2000-2019. The same information
as Sup3rCC's inputs. `scripts/fetch_sup3rcc_wind.py` subsets Sup3rCC v0.2.2 (TaiESM1) hourly 10 m wind speed to the
box as daily means (`data/raw/sup3rcc/ws10_taiesm1_2000-2019.nc`); `scripts/compare_sup3rcc.py` compares
climatologies (Sup3rCC is a climate realisation, not the historical weather, so no day-by-day scores for it).

```bash
.venv/bin/python scripts/build_wind_data.py            # ~45 min, ~300 GB of S3 reads, resumable per year
.venv/bin/python scripts/fetch_sup3rcc_wind.py         # ~80 min
export CDB_ROOT=data/raw/conus404-wind                 # then the usual jobs with DOMAIN=US,EXP=wind
.venv/bin/python scripts/compare_sup3rcc.py            # figs/wind_*.png, figs/wind_stats.json
```

Results (test 2000-2019, 10 members, cross-fitted flow; mean net best at step 14k, flow at 24k, ~5 GPU-hours total):

| | u10 | v10 | ws10 |
|---|---|---|---|
| ensemble-mean RMSE (m/s) | 0.21 | 0.24 | 0.38 |
| CRPS (m/s) | 0.10 | 0.12 | 0.19 |
| spread (m/s) | 0.15 | 0.17 | 0.25 |
| mean bias map, RMS (m/s) | 0.01 | 0.01 | 0.03 |
| annual-max bias map, RMS (m/s) | 0.09 | 0.09 | 0.27 |
| RALSD (dB^2) | 0.02 | 0.01 | 0.01 |

For scale, the daily-mean 10 m speed over the box has mean 3.85 and std 1.40 m/s, so the ensemble-mean RMSE is about
a quarter of the day-to-day variability. The task is easier than the benchmark's: the predictors contain the coarse
10 m wind itself (as in Sup3rCC), while CORDEX-ML-Bench predicts pr/tasmax from free-atmosphere fields.

Against Sup3rCC (TaiESM1, bias-corrected to WTK/HRRR, so part of the difference is dataset disagreement with
CONUS404): Sup3rCC's 2000-2019 mean 10 m speed over the box is 4.42 m/s vs 3.85 in CONUS404 (mean-map bias RMS 0.61
m/s, pattern correlation 0.76, Weibull shape 2.68 vs 2.87, mean annual maximum 10.9 vs 10.2 m/s); ours sits on the
truth climatology (mean-map bias RMS 0.03 m/s) because it is trained on it. The comparable claim is therefore about
realism and calibration (spectra, tails, rank histograms in `figs/wind_*.png`), not about which product is "right"
for the Great Plains. Sup3rCC has no per-input ensemble, so CRPS and spread have no counterpart there.
On those: one flow member reproduces the truth PDF (Weibull k 2.91 vs 2.87), the upper quantiles out to the
1-in-10,000 pixel-day, the spatial spectrum and the seasonal cycle; Sup3rCC's spectrum has the right slope but sits
~40% high (its larger variance), and its tail is heavier up to the 1-in-1,000 level. Our ensemble is still
under-dispersed (ws10 spread/skill 0.67, U-shaped rank histogram with 13% of truths outside the ensemble).

### Same-GCM test (experiment `wind_era5`)

TaiESM1 publishes no daily 10 m wind components, so this model takes the benchmark's 15 pressure-level predictors
`{q,t,u,v,z}_{500,700,850}` on a 16x16 block of the TaiESM1 grid. It is trained on ERA5 (which drives CONUS404) and
applied to ERA5 2000-2019 (day by day) and to TaiESM1 2000-2019 quantile-mapped to ERA5 (the same GCM run Sup3rCC
downscales). Daily-mean 10 m speed, 2000-2019 (`figs/wind_*.png`, `figs/wind_stats.json`):

| product | mean | p99 | mean annual max | mean-map bias RMS vs CONUS404 | mean bias vs 27 ASOS stations | station-pattern corr |
|---|---|---|---|---|---|---|
| CONUS404 | 3.85 | 8.03 | 10.2 | 0 | -1.26 | 0.43 |
| Sup3rCC, TaiESM1 | 4.42 | 9.34 | 10.9 | 0.61 | -0.66 | 0.43 |
| ours, TaiESM1-driven | 3.85 | 7.66 | 9.2 | 0.03 | -1.27 | 0.44 |
| ours, ERA5-driven | 3.84 | 7.84 | 9.5 | 0.03 | -1.28 | 0.45 |

ERA5-driven, day by day against CONUS404: ws10 ensemble-mean RMSE 0.63 m/s, CRPS 0.34, spread 0.43 (spread/skill
0.68). The GCM-driven run reproduces the CONUS404 climatology but its extremes are too weak (p99 -0.37, annual max
-1.0 m/s); Sup3rCC's are too strong (+1.3, +0.7). Against ASOS both CONUS404 and everything trained on it are 1.3 m/s
too slow (stations are open airport sites, the grid is a 4 km average); Sup3rCC, tuned to the windier WTK/HRRR, is
closer to the stations on the mean (-0.66) and the tail, and no product resolves the station-to-station pattern
(r ~ 0.43 for all). Which product is better therefore depends on the reference: CONUS404 favours ours, ASOS favours
Sup3rCC's level, and neither reference is the ground truth for a 4 km cell.

### Upstate New York (region `NY`, Maple Ridge wind farm)

`slurm/wind_region.sh NY` repeats the same-GCM test on a box centred on the Maple Ridge wind farm, Tug Hill
(43.75N 75.55W; regions are defined in `scripts/regions.py`, selected with `WIND_DOMAIN`). ERA5 predictors come from
WeatherBench2 at 1.5 deg (`fetch_era5_taiesm1.py --source wb2`, about an hour for 40 years; correlation > 0.993 with
the CDS-derived fields over the Great Plains). Daily-mean 10 m speed, 2000-2019 (`figs/wind_NY_*`):

| product | box mean | box p99 | bias map RMS vs CONUS404 | pattern corr | wind-farm pixel mean | wind-farm pixel p99 | mean bias vs 32 ASOS stations | station corr |
|---|---|---|---|---|---|---|---|---|
| CONUS404 | 3.35 | 10.55 | 0 | 1 | 4.76 | 10.8 | -0.33 | 0.65 |
| Sup3rCC, TaiESM1 | 3.52 | 9.73 | 0.77 | 0.80 | 4.23 | 9.0 | -0.05 | 0.79 |
| ours, TaiESM1-driven | 3.30 | 10.14 | 0.08 | 0.999 | 4.72 | 11.0 | -0.36 | 0.65 |
| ours, ERA5-driven | 3.30 | 10.34 | 0.06 | 1.000 | 4.72 | 10.5 | -0.37 | 0.65 |

ERA5-driven, day by day against CONUS404: ws10 ensemble-mean RMSE 0.62 m/s, CRPS 0.31, spread 0.39. Same picture as
the Great Plains: ours reproduces CONUS404 (including the ridge-top wind farm pixel and its seasonal cycle), Sup3rCC
differs from CONUS404 pixel by pixel (ridges weaker, valleys and lake shore stronger) but agrees better with the ASOS
stations in both level and station-to-station pattern.

## Layout

```
downscaling/data.py      benchmark I/O, normalisation, Conditioner
downscaling/unet.py      U-Net (shared by both stages), make_net
downscaling/flow.py      flow-matching loss, Heun sampler, fair CRPS
downscaling/bench_eval/  official diagnostics.py / indices.py (vendored)
scripts/train.py         mean or flow stage, resumable
scripts/predict.py       benchmark-format predictions (ensemble or deterministic)
scripts/evaluate.py      official metrics reduced as in the paper's scorecards (RMS over the domain) + ensemble scores
scripts/figures.py       result figures for the three benchmark domains
scripts/build_wind_data.py, fetch_sup3rcc_wind.py, fetch_era5_taiesm1.py, build_era5_wind.py, fetch_asos_wind.py,
  compare_sup3rcc.py, regions.py   wind datasets and the Sup3rCC comparison (slurm/wind_region.sh runs all of it)
slurm/                   train.sbatch, predict.sbatch, chain.sh
tests/test_smoke.py      synthetic end-to-end check (pr/tasmax on lat/lon, wind on y/x)
notes/                   the project notes (PDF)
```

## Not done yet, on purpose

- Mass-conservation constraint (notes Sec. 3.4): not applicable here, the benchmark has no coarse precipitation predictor.
- Day-of-year input, attention layers, DDP, wandb, Bernoulli-gamma head: add when the first NZ results say what is missing.

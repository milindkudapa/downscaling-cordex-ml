# Running the downscaling models on Insomnia (inference only)

This guide takes you from nothing to downscaled predictions and scores. The models are already trained on Ginsburg;
you only copy them and run them. Code: https://github.com/milindkudapa/downscaling-cordex-ml (commit `e1966e5`); the
pull script below also copies the same code, so you do not need git.

## 1. Copy the files (about 34 GB)

Milind puts `pull_downscaling.sh` in your Insomnia home. On an Insomnia login or transfer node, inside `tmux`:

```bash
tmux new -s pull
bash ~/pull_downscaling.sh /path/to/your/insomnia/scratch/climate-downscaling --inference
```

Milind types the Ginsburg password and Duo once when it asks. If the transfer stops, run the same line again: it
resumes. Use scratch, not your home folder (the environment alone is several GB).

You get two folders:

| folder | contents |
|---|---|
| `code/` | the code, with `code/data -> ../data` |
| `data/runs/` | trained models (13 checkpoints) |
| `data/raw/` | test inputs, ground truth for scoring, output templates, Sup3rCC and station data for the wind comparison |

The script has already replaced Milind's paths and email in `code/slurm/` and set the uv cache to your scratch.

## 2. Build the Python environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # installs uv, if you do not have it
cd /path/to/your/insomnia/scratch/climate-downscaling/code
uv sync                                                # Python 3.12 + PyTorch (CUDA 12.8 build) into .venv
.venv/bin/python tests/test_smoke.py                   # CPU, ~5 min; prints "smoke test ... passed" twice
```

Check the GPU build on a GPU node:

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If it prints `False`, the node's NVIDIA driver is older than the CUDA 12.8 build expects (`nvidia-smi` shows the
driver). Switch to the CUDA 12.6 build and resync:

```bash
sed -i 's/cu128/cu126/g' pyproject.toml && uv sync
```

## 3. The trained models

Each model needs two checkpoints, `mean/best.pt` (a U-Net that predicts the mean field) and `flow_xfit/best.pt` (a
flow-matching network that adds realistic small-scale variability and gives a 10-member ensemble).

| model | region | predicts | inputs | `CDB_ROOT` | `--domain` `--experiment` |
|---|---|---|---|---|---|
| CORDEX-ML-Bench | New Zealand, South Africa, Alps | daily precipitation `pr` (mm/day), max temperature `tasmax` (K) | 15 upper-air fields at 2 deg | not needed | `NZ`/`SA`/`ALPS` `ESD_pseudo_reality` |
| Wind, surface inputs | Great Plains | daily-mean 10 m wind `u10`, `v10`, speed `ws10` (m/s) | 6 coarsened CONUS404 surface fields | `data/raw/conus404-wind` | `US` `wind` |
| Wind, upper-air inputs | Great Plains, upstate New York (Maple Ridge wind farm) | same | ERA5 or climate-model (TaiESM1) upper-air fields | `data/raw/era5-wind` | `US`/`NY` `wind_era5` |

Test input files each model can run on (`--only` picks one by any part of its path):

| model | test inputs | already validated |
|---|---|---|
| CORDEX | 12 per region: `historical` 1981-2000, `mid_century` 2041-2060, `end_century` 2080-2099, each `perfect`/`imperfect`, each for two climate models | `historical/predictors/perfect` with the training climate model |
| `wind` | `historical/predictors/perfect/CONUS404_2000-2019.nc` | yes |
| `wind_era5` | `historical/predictors/reanalysis/ERA5_2000-2019.nc`, `historical/predictors/imperfect/TaiESM1_2000-2019.nc` | yes, both regions |

There is no `wind` model for New York (only `wind_era5`).

## 4. Run inference

Always run from `code/`. The general form:

```bash
cd /path/to/your/insomnia/scratch/climate-downscaling/code
[CDB_ROOT=...] .venv/bin/python scripts/predict.py --domain D --experiment E --flow flow_xfit --only PATTERN
```

| option | meaning | default |
|---|---|---|
| `--flow flow_xfit` | which flow checkpoint to use (always `flow_xfit`; NZ also has an older `flow`) | `flow` |
| `--only PATTERN` | run only test files whose path contains PATTERN; without it, all test files of the model | all |
| `--members N` | ensemble size | 10 |
| `--steps N` | ODE solver steps per member (fewer is faster, slightly less accurate) | 32 |
| `--deterministic` | mean U-Net only, one member, no ensemble; fast, runs on CPU | off |
| `--batch N` | days per GPU batch; lower it if the GPU runs out of memory | 64 |
| `--seed N` | random seed of the ensemble | 0 |
| `--out DIR` | output folder | `data/submissions/res<flow>` |

Examples:

```bash
# New York wind driven by ERA5, 2000-2019, 10 members (GPU, ~2.5 h)
CDB_ROOT=data/raw/era5-wind .venv/bin/python scripts/predict.py --domain NY --experiment wind_era5 --flow flow_xfit --only reanalysis

# same model driven by the TaiESM1 climate model
CDB_ROOT=data/raw/era5-wind .venv/bin/python scripts/predict.py --domain NY --experiment wind_era5 --flow flow_xfit --only TaiESM1

# Great Plains wind from surface inputs
CDB_ROOT=data/raw/conus404-wind .venv/bin/python scripts/predict.py --domain US --experiment wind --flow flow_xfit

# New Zealand precipitation and temperature, historical test
.venv/bin/python scripts/predict.py --domain NZ --experiment ESD_pseudo_reality --flow flow_xfit --only historical/predictors/perfect/ACCESS-CM2

# quick check that everything works (GPU, a few minutes)
CDB_ROOT=data/raw/era5-wind .venv/bin/python scripts/predict.py --domain NY --experiment wind_era5 --flow flow_xfit --only reanalysis --members 2 --steps 8 --out /tmp/test_pred

# mean model only (CPU is fine, minutes)
.venv/bin/python scripts/predict.py --domain NZ --experiment ESD_pseudo_reality --deterministic --only historical/predictors/perfect/ACCESS-CM2
```

Output: one NetCDF per test file, at
`data/submissions/resflow_xfit/<D>_Domain/<E>/<period>/<condition>/Predictions_<variables>_<input file name>`,
for example `.../NY_Domain/wind_era5/historical/reanalysis/Predictions_u10_v10_ws10_ERA5_2000-2019.nc`.
Each variable has dimensions `(member, time, lat, lon)` for CORDEX or `(member, time, y, x)` with 2-D `lat`/`lon`
coordinates for wind (no `member` with `--deterministic`).

Cost per 20-year file with 10 members x 32 steps: 2.5 to 4.5 GPU-hours on an A40/A100 and about 15 GB of RAM;
files are 6 to 12 GB. Cost scales with members x steps.

## 5. Request a GPU and run it as a SLURM job

Do not run models on the Insomnia login node (`insomnia.rcs.columbia.edu`). Request a compute node first.

**Find your account name.** Jobs are charged to your group's account. Ask your PI, or list the accounts you belong to:

```bash
sacctmgr show assoc user=$USER format=account%20,partition%20
```

**Interactive GPU session**, for the quick test and short runs (here 2 hours, 1 GPU):

```bash
srun --pty -t 0-02:00 --gres=gpu:1 --mem=64G -c 8 -A ACCOUNT /bin/bash
cd /path/to/your/insomnia/scratch/climate-downscaling/code
nvidia-smi                       # confirms you are on a GPU node
```

**Batch job**, for full 10-member runs (2.5 to 4.5 hours per file). `slurm/predict.sbatch` still has Ginsburg
settings. Change its header lines to:

```bash
#SBATCH --account=ACCOUNT          # your Insomnia account
#SBATCH --gres=gpu:1               # one GPU; delete the --constraint="a100|a40" line
#SBATCH --time=12:00:00            # within your account's time limit
#SBATCH --mem=64G
```

Delete `#SBATCH --partition=short` unless your group uses a named partition. If you need a specific GPU type, the
Insomnia docs list the `--gres` form for it. Then submit:

```bash
# wind models need CDB_ROOT exported; --export=ALL passes it to the job
export CDB_ROOT=data/raw/era5-wind
sbatch --export=ALL,DOMAIN=NY,EXP=wind_era5,EXTRA="--flow flow_xfit --only reanalysis" slurm/predict.sbatch

unset CDB_ROOT
sbatch --export=ALL,DOMAIN=NZ,EXP=ESD_pseudo_reality,EXTRA="--flow flow_xfit --only historical/predictors/perfect/ACCESS-CM2" slurm/predict.sbatch
```

Watch and manage jobs with `squeue -u $USER`, `sacct -j JOBID` and `scancel JOBID`. Logs go to `code/logs/`.

**Insomnia documentation** (account names, GPU types, time limits and examples):
- Getting started: https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145140/Insomnia+Getting+Started
- Submitting jobs: https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145134/Insomnia+-+Submitting+Jobs
- Job examples, including GPU jobs: https://columbiauniversity.atlassian.net/wiki/spaces/rcs/pages/62145126/Insomnia+-+Job+Examples
- Help: hpc-support@columbia.edu

## 6. Score the predictions

Day-by-day scores against the truth (RMSE, bias, extremes, spectra, CRPS and ensemble spread) for predictions whose
inputs follow real weather (CORDEX `perfect`, wind `perfect` and `reanalysis`):

```bash
.venv/bin/python scripts/evaluate.py \
  --pred data/submissions/resflow_xfit/NY_Domain/wind_era5/historical/reanalysis/Predictions_u10_v10_ws10_ERA5_2000-2019.nc \
  --truth data/raw/era5-wind/NY_domain/test/historical/target/u10_v10_ws10_CONUS404_2000-2019.nc
```

Truth files: `data/raw/<dataset>/<D>_domain/test/<period>/target/` (for CORDEX South Africa the second climate model
is spelled `Nor-ESM2-MM` there, `NorESM2-MM` in the inputs). Scores print and are saved next to the prediction as
`<file>.metrics.json`.

Climate-model-driven predictions (`TaiESM1`, CORDEX `imperfect`) do not follow the historical weather, so compare
them by climatology instead, together with NREL's Sup3rCC and the weather stations:

```bash
WIND_DOMAIN=NY .venv/bin/python scripts/compare_sup3rcc.py    # or WIND_DOMAIN=US; needs 96 GB RAM, ~10 min
```

It writes figures `figs/wind_NY_*.png` and numbers `figs/wind_NY_stats.json`, skipping any prediction file that
does not exist yet. For the CORDEX regions, `scripts/figures.py` makes maps, spectra and scorecards.

## 7. Good to know

- `README.md` in `code/` has the method and all results so far; `notes/improvement_plan.md` lists known weaknesses
  (ensemble slightly too narrow, wind extremes slightly weak).
- Everything is daily means; wind is at 10 m, not turbine hub height.
- The CORDEX future-period and `imperfect` test files have never been run; results there are untested.
- Questions: Milind (mck2199).

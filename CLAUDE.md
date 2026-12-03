# CLAUDE.md

Generative downscaling (U-Net mean + flow-matching residual) on CORDEX-ML-Bench. Read README.md first; `notes/ClimateDownscaling_ML.pdf` is the design document.

## Environment
- Python via `uv` (3.12). `.venv` and `data` are symlinks to scratch: `/burg/glab/users/mck2199/home_offload/climate-downscaling/.venv` and `/burg/glab/users/mck2199/climate-downscaling`. Home quota is 50 GB: never put data, venvs or checkpoints in home.
- `pyproject.toml` pins the uv cache to scratch and torch to the cu128 wheel index (the cluster driver is older than CUDA 13).
- Run things with `.venv/bin/python ...` or `uv run ...` from the project root.

## Compute (Columbia Ginsburg, account `glab`)
- The session node has no GPU and no NVIDIA driver. GPU work goes through `sbatch` (`slurm/*.sbatch`): `--partition=short --gres=gpu:1 --constraint="a100|a40"`, 12 h max; `train.py` resumes from `last.pt`, `slurm/chain.sh` submits dependent jobs.
- Submit SLURM jobs only for work that needs a GPU or takes more than about an hour; anything smaller runs on the session node directly. Never the login node.

## Data
- Layout and conventions: docstring at the top of `downscaling/data.py`. Test targets exist under `test/<period>/target/`; checkpoint selection uses held-out training years (`--val-years`, default last two of each block), final scores use the test targets.
- Normalisation stats are computed from the training years and saved inside checkpoints; nothing is cached on disk.

## Checks
- `.venv/bin/python tests/test_smoke.py` runs the whole pipeline on synthetic data (CPU, ~5 min on 8 free cores). Run it after touching `downscaling/` or `scripts/`. The session node is shared and often overloaded (torch spawns 64 threads and crawls); if `uptime` shows load > 32, submit it instead: `sbatch --account=glab --partition=short --cpus-per-task=8 --mem=32G --time=01:30:00 --export=ALL,OMP_NUM_THREADS=8 --wrap "cd $PWD && .venv/bin/python tests/test_smoke.py"`.
- Targets are per experiment (`data.py: TARGETS_BY_EXP`, default pr/tasmax); the US wind experiment uses `CDB_ROOT=data/raw/conus404-wind`, `DOMAIN=US`, `EXP=wind` (README, Wind section).

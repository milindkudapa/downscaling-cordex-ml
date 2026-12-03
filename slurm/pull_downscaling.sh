#!/bin/bash
# Pull the climate-downscaling data, trained models (runs/) and code from Ginsburg to this machine, then set the
# code up to use them. Run it inside tmux on the destination cluster:
#
#     bash pull_downscaling.sh DEST            # everything: ~154 GB
#     bash pull_downscaling.sh DEST --lean     # without submissions/ (saved predictions, regenerable): ~71 GB
#     bash pull_downscaling.sh DEST --inference  # only what inference needs (test inputs, best checkpoints): ~34 GB
#
# DEST should be on scratch, not home. It asks once for the Ginsburg login (mck2199 + Duo); the login is shared by
# both transfers and closed at the end. Rerun the same command to resume an interrupted transfer.
# Result: DEST/data (data, runs/ checkpoints, predictions) and DEST/code (code, with data -> ../data).
set -euo pipefail
DEST=$(realpath -m "${1:?usage: bash pull_downscaling.sh DEST [--lean|--inference]}")
LEAN=${2:-}
HOST=mck2199@burg.rcs.columbia.edu
SRC=/burg/glab/users/mck2199/climate-downscaling

mkdir -p "$DEST" "$HOME/.ssh"
SSH="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=10m"
EXCL=(--exclude '/raw/cordex-ml-bench/*.zip' --exclude /fake/ --exclude /code/ --exclude /pull_downscaling.sh)
[ "$LEAN" = --lean ] && EXCL+=(--exclude /submissions/)
if [ "$LEAN" = --inference ]; then  # test inputs + truth, templates, best checkpoints, comparison data
  EXCL=(--prune-empty-dirs --include='*/' --include='/runs/*/*/mean/best.pt' --include='/runs/*/*/flow_xfit/best.pt'
        --include='/runs/*/*/flow/best.pt' --include='/raw/*/templates/**' --include='/raw/*/*_domain/test/**'
        --include='/raw/sup3rcc/ws10_taiesm1_*.nc' --include='/raw/asos/ws10_asos_*.nc' --exclude='*')
fi

# -L turns the 12 internal symlinks (raw/era5-wind -> raw/conus404-wind) into real files
rsync -aL --partial --info=progress2 -e "$SSH" "${EXCL[@]}" "$HOST:$SRC/" "$DEST/data/"
rsync -a -e "$SSH" "$HOST:$SRC/code/" "$DEST/code/"
$SSH -O exit "$HOST" 2>/dev/null || true

cd "$DEST/code"
[ -e data ] || ln -s ../data data
mkdir -p logs
sed -i "s#/burg-archive/home/mck2199/climate-downscaling#$PWD#g" slurm/*.sbatch slurm/*.sh
sed -i "s#mck2199@columbia.edu#$USER@columbia.edu#" slurm/*.sbatch
sed -i "s#^cache-dir = .*#cache-dir = \"$DEST/.uv-cache\"#" pyproject.toml

cat <<EOF

Done: data in $DEST/data, code in $DEST/code. Setup and inference: $DEST/code/INFERENCE.md
Next:
  cd $DEST/code && uv sync && .venv/bin/python tests/test_smoke.py
  Edit the #SBATCH lines in slurm/*.sbatch for this cluster (account glab, partition short, constraint a100|a40
  are Ginsburg settings).
  Trained models: data/runs/<region>/<experiment>/{mean,flow_xfit}/best.pt; latest is data/runs/NY/wind_era5.
EOF

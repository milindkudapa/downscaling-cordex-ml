"""CORDEX-ML-Bench I/O: read the benchmark NetCDFs directly, normalise, and build the model conditioning.

Layout under ROOT (data/raw/cordex-ml-bench, a symlink to scratch):
  <DOMAIN>_domain/train/<experiment>/predictors/<GCM>_<period>.nc     15 vars {q,t,u,v,z}_{500,700,850} [time,16,16] (2 deg)
  <DOMAIN>_domain/train/<experiment>/predictors/Static_fields.nc      orog [128,128] (~0.1 deg)
  <DOMAIN>_domain/train/<experiment>/target/pr_tasmax_<GCM>_<period>.nc   pr (mm/day), tasmax (K) [time,128,128]
  <DOMAIN>_domain/test/<period>/predictors/<perfect|imperfect>/<GCM>_<years>.nc
  templates/{pr,tasmax}_<DOMAIN>.nc                                   coordinate templates for prediction files
The US wind experiment (CONUS404, built by scripts/build_wind_data.py, CDB_ROOT=data/raw/conus404-wind) uses the same
layout with domain US, experiment wind, targets u10/v10/ws10 (m/s) on a 128x128 (y, x) grid with 2-D lat/lon, and
6 coarse predictors on a 16x16 100 km (y, x) grid. Experiment wind_era5 (CDB_ROOT=data/raw/era5-wind) has the same
targets but the 15 benchmark predictors from ERA5 on a 16x16 block of the TaiESM1 grid, so it can be driven by the GCM.
Normalisation statistics are computed from the training years and stored inside checkpoints, not on disk.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

_PROJ = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("CDB_ROOT", _PROJ / "data/raw/cordex-ml-bench"))
RUNS = Path(os.environ.get("CDB_RUNS", _PROJ / "data/runs"))
TRAIN_GCM = {"ALPS": "CNRM-CM5", "NZ": "ACCESS-CM2", "SA": "ACCESS-CM2", "US": "CONUS404", "NY": "CONUS404"}
TRANSFER_GCM = {"ALPS": "MPI-ESM-LR", "NZ": "EC-Earth3", "SA": "NorESM2-MM"}
TRAIN_PERIOD = {"ESD_pseudo_reality": "1961-1980", "Emulator_hist_future": "1961-1980_2080-2099", "wind": "1980-1999",
                "wind_era5": "1980-1999"}
TRAIN_SOURCE = {"wind_era5": "ERA5"}  # predictor file name prefix when it differs from TRAIN_GCM (targets keep TRAIN_GCM)
TARGETS = ("pr", "tasmax")
TARGETS_BY_EXP = {"wind": ("u10", "v10", "ws10"), "wind_era5": ("u10", "v10", "ws10")}  # daily-mean 10 m wind components and speed
LOG1P = {"pr"}  # log1p before the z-score
NONNEG = {"pr", "ws10"}  # clipped at 0 after denormalisation
_DROP = ["time_bnds", "lon_bnds", "lat_bnds", "crs", "height"]  # non-predictor variables present in some files


def targets(experiment: str) -> tuple[str, ...]:
    return TARGETS_BY_EXP.get(experiment, TARGETS)


def experiment_dir(domain: str, experiment: str) -> Path:
    for name in (experiment, experiment.replace("pseudo_reality", "pseudo-reality")):
        p = ROOT / f"{domain}_domain/train/{name}"
        if p.is_dir():
            return p
    raise FileNotFoundError(f"no training data for {domain}/{experiment} under {ROOT}")


def test_files(domain: str) -> list[Path]:
    """All test predictor files: .../test/<period>/predictors/<condition>/<GCM>_<years>.nc"""
    return sorted((ROOT / f"{domain}_domain/test").glob("*/predictors/*/*.nc"))


def default_val_years(experiment: str) -> list[int]:
    """Last two years of every training block: 1961-1980_2080-2099 -> [1979, 1980, 2098, 2099]."""
    years = []
    for block in TRAIN_PERIOD[experiment].split("_"):
        end = int(block.split("-")[1])
        years += [end - 1, end]
    return years


def dates(ds: xr.Dataset) -> np.ndarray:
    """YYYY-MM-DD strings; works for datetime64 and cftime (365-day) calendars alike."""
    return np.array([str(t)[:10] for t in ds["time"].values])


def open_predictors(path) -> tuple[np.ndarray, list[str], xr.Dataset]:
    """-> x [N,C,h,w] float32 (NaN kept), sorted channel names, dataset."""
    ds = xr.open_dataset(path).drop_vars(_DROP, errors="ignore")
    names = sorted(v for v in ds.data_vars if ds[v].ndim == 3 and ds[v].dims[0] == "time")  # skips grid-mapping scalars etc.
    dims = ds[names[0]].dims
    assert dims[-2:] in (("lat", "lon"), ("y", "x")), dims
    x = ds[names].to_array("v").transpose("time", "v", ...).values.astype(np.float32)
    return x, names, ds


def open_targets(path, names=TARGETS) -> tuple[np.ndarray, xr.Dataset]:
    """-> y [N,len(names),H,W] float32 (pr in mm/day, tasmax in K, wind in m/s; NaN kept), dataset."""
    ds = xr.open_dataset(path).drop_vars(_DROP, errors="ignore")
    ys = []
    for v in names:
        a = ds[v].values.astype(np.float32)
        if v == "pr" and ds[v].attrs.get("units", "").startswith("kg"):  # kg m-2 s-1 -> mm/day
            a = a * 86400.0
        ys.append(a)
    return np.stack(ys, 1), ds


def sampling_grid(coarse: xr.Dataset, fine: xr.Dataset) -> np.ndarray:
    """grid_sample coordinates ([-1,1]; x=column, y=row) of every fine pixel inside the coarse array -> [H,W,2].

    Uses the projected (y, x) axes when both grids share them, otherwise geographic lat/lon. The ALPS target
    sits on a Lambert grid with 2-D lat/lon while the coarse grids are regular lat/lon; np.interp handles both.
    """
    axes = ("y", "x") if ("x" in coarse.dims and "x" in fine.dims) else ("lat", "lon")
    out = []
    for ax in axes:
        c = coarse[ax].values.astype(float)
        f = fine[ax].values.astype(float)
        assert c.ndim == 1, f"coarse {ax} must be 1-D"
        if ax == "lon":  # same branch of the circle for both grids, starting at the coarse grid's lowest edge
            start = min(c[0], c[-1])
            c = (c - start) % 360 + start
            f = (f - start) % 360 + start
        if f.min() < c.min() or f.max() > c.max():
            raise ValueError(f"fine {ax} range [{f.min():.2f}, {f.max():.2f}] outside coarse [{c.min()}, {c.max()}]")
        order = np.argsort(c)
        idx = np.interp(f, c[order], np.arange(c.size, dtype=float)[order])
        out.append(2 * idx / (c.size - 1) - 1)
    row, col = out
    if row.ndim == 1:
        col, row = np.meshgrid(col, row)
    return np.stack([col, row], -1).astype(np.float32)


def load_training(domain: str, experiment: str, val_years) -> dict:
    d = experiment_dir(domain, experiment)
    gcm, period = TRAIN_GCM[domain], TRAIN_PERIOD[experiment]
    x, names, dsx = open_predictors(d / f"predictors/{TRAIN_SOURCE.get(experiment, gcm)}_{period}.nc")
    names_y = targets(experiment)
    y, dsy = open_targets(d / f"target/{'_'.join(names_y)}_{gcm}_{period}.nc", names_y)
    assert np.array_equal(dates(dsx), dates(dsy)), "predictor and target dates differ"
    static = xr.open_dataset(next((d / "predictors").glob("[Ss]tatic*.nc")))
    orog = static["orog"].values.astype(np.float32)
    grid = sampling_grid(dsx, dsy)
    years = np.array([int(s[:4]) for s in dates(dsy)])
    val = np.isin(years, list(val_years))
    tr = ~val
    ytr = [np.log1p(np.maximum(y[tr, k], 0)) if v in LOG1P else y[tr, k] for k, v in enumerate(names_y)]
    stats = dict(
        x_names=names,
        y_names=list(names_y),
        x_mean=np.nanmean(x[tr], (0, 2, 3)).tolist(),
        x_std=np.nanstd(x[tr], (0, 2, 3)).tolist(),
        y_mean=[float(np.nanmean(a)) for a in ytr],
        y_std=[float(np.nanstd(a)) for a in ytr],
        orog_min=float(np.nanmin(orog)),
        orog_max=float(np.nanmax(orog)),
    )
    return dict(x=x, y=y, orog=orog, grid=grid, stats=stats, val=val, dates=dates(dsy))


def _t(v, like):
    return torch.tensor(v, dtype=like.dtype, device=like.device)


def norm_x(x: torch.Tensor, s: dict) -> torch.Tensor:
    """Per-channel z-score; missing values (850 hPa below terrain) become 0 = the channel mean."""
    return torch.nan_to_num((x - _t(s["x_mean"], x).view(1, -1, 1, 1)) / _t(s["x_std"], x).view(1, -1, 1, 1))


def norm_y(y: torch.Tensor, s: dict) -> torch.Tensor:
    """LOG1P variables (pr) -> log1p then z-score; the rest -> z-score. NaN stays NaN (masked in the losses)."""
    y = y.clone()
    for k, v in enumerate(s.get("y_names", TARGETS)):
        if v in LOG1P:
            y[:, k] = torch.log1p(y[:, k].clamp_min(0))
    return (y - _t(s["y_mean"], y).view(1, -1, 1, 1)) / _t(s["y_std"], y).view(1, -1, 1, 1)


def denorm_y(z: torch.Tensor, s: dict) -> torch.Tensor:
    y = z * _t(s["y_std"], z).view(1, -1, 1, 1) + _t(s["y_mean"], z).view(1, -1, 1, 1)
    for k, v in enumerate(s.get("y_names", TARGETS)):
        if v in LOG1P:
            y[:, k] = torch.expm1(y[:, k])
        if v in NONNEG:
            y[:, k] = y[:, k].clamp_min(0)
    return y


def norm_orog(o: torch.Tensor, s: dict) -> torch.Tensor:
    return (o - s["orog_min"]) / (s["orog_max"] - s["orog_min"])


class Conditioner(torch.nn.Module):
    """Normalised coarse predictors [B,C,h,w] -> (fine-grid channels [B,C+1,H,W]: predictors resampled onto the
    target pixels plus orography; global context [B,C*h*w]: the flattened coarse field)."""

    def __init__(self, grid, orog):
        super().__init__()
        self.register_buffer("grid", torch.as_tensor(grid)[None])  # [1,H,W,2]
        self.register_buffer("orog", torch.as_tensor(orog)[None, None])  # [1,1,H,W]

    def forward(self, x):
        B = x.shape[0]
        fine = F.grid_sample(x, self.grid.expand(B, -1, -1, -1), mode="bilinear", align_corners=True)
        return torch.cat([fine, self.orog.expand(B, -1, -1, -1)], 1), x.flatten(1)

"""Assemble experiment wind_era5 under data/raw/era5-wind (use it as CDB_ROOT) from the caches written by
scripts/fetch_era5_taiesm1.py and the CONUS404 targets of data/raw/conus404-wind:

  US_domain/train/wind_era5/predictors/ERA5_1980-1999.nc                 15 predictors on the 16 x 16 TaiESM1 cells
  US_domain/train/wind_era5/{predictors/Static_fields.nc, target/...}    symlinks to the CONUS404 wind files
  US_domain/test/historical/predictors/reanalysis/ERA5_2000-2019.nc      day-by-day comparable with CONUS404
  US_domain/test/historical/predictors/imperfect/TaiESM1_2000-2019.nc    TaiESM1 (historical + ssp245 from 2015),
                                                                          quantile-mapped to ERA5
  templates/ -> CONUS404 wind templates

Bias correction: empirical quantile mapping per variable, pixel and calendar month, fitted on 1980-2014 (TaiESM1
historical vs ERA5, 99 quantiles, constant shift beyond the end quantiles) and applied to 2000-2019. Sup3rCC applies
trend-preserving QDM at its 100 km stage; over 2000-2019 the two differ little.
# ponytail: plain QM, use QDM before applying this to far-future years.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from regions import DOM, SFX

ROOT = Path("data/raw/era5-wind")
CACHE = ROOT / f"cache{SFX}"
SRC = Path("data/raw/conus404-wind")
CMIP = {"ua": "u", "va": "v", "ta": "t", "hus": "q", "zg": "z"}
LEVELS = [500, 700, 850]
Q = np.linspace(0.01, 0.99, 99)
ENC = {"zlib": True, "complevel": 1, "dtype": "float32"}


def era5(y0, y1):
    return xr.open_mfdataset([CACHE / f"era5_{y}.nc" for y in range(y0, y1 + 1)], combine="by_coords").load()


def taiesm1():
    ds = xr.Dataset()
    for var, short in CMIP.items():
        da = xr.open_dataset(CACHE / f"taiesm1_{var}.nc")[var]
        for p in LEVELS:
            ds[f"{short}_{p}"] = da.sel(plev=p * 100).drop_vars("plev", errors="ignore").astype("float32")
    return ds.drop_vars([c for c in ds.coords if c not in ("time", "lat", "lon")]).load()


def qmap(model_hist, obs_hist, model):
    """Empirical quantile mapping along axis 0 for every pixel; values outside the fitted range get the end shift."""
    qm, qo = np.quantile(model_hist, Q, 0), np.quantile(obs_hist, Q, 0)  # [99, H, W]
    out = np.empty_like(model)
    for j in range(model.shape[1]):
        for i in range(model.shape[2]):
            x, a, b = model[:, j, i], qm[:, j, i], qo[:, j, i]
            y = np.interp(x, a, b)
            y = np.where(x < a[0], x + (b[0] - a[0]), y)
            out[:, j, i] = np.where(x > a[-1], x + (b[-1] - a[-1]), y)
    return out


def bias_correct(gcm, ref):
    """gcm, ref: datasets with the same variables; fit 1980-2014 per calendar month, apply to all of gcm."""
    gh, rh = gcm.sel(time=slice("1980", "2014")), ref.sel(time=slice("1980", "2014"))
    out = gcm.copy()
    for v in gcm.data_vars:
        a = gcm[v].values.copy()
        for m in range(1, 13):
            sel = gcm.time.dt.month.values == m
            a[sel] = qmap(gh[v].values[gh.time.dt.month.values == m], rh[v].values[rh.time.dt.month.values == m], gcm[v].values[sel])
        out[v] = (gcm[v].dims, a)
    return out


def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src.resolve())


def write(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding={v: ENC for v in ds.data_vars})
    print("wrote", path, dict(ds.sizes), flush=True)


def main():
    tr = ROOT / f"{DOM}_domain/train/wind_era5"
    link(tr / "predictors/Static_fields.nc", SRC / f"{DOM}_domain/train/wind/predictors/Static_fields.nc")
    link(tr / "target/u10_v10_ws10_CONUS404_1980-1999.nc", SRC / f"{DOM}_domain/train/wind/target/u10_v10_ws10_CONUS404_1980-1999.nc")
    link(ROOT / f"{DOM}_domain/test/historical/target/u10_v10_ws10_CONUS404_2000-2019.nc",
         SRC / f"{DOM}_domain/test/historical/target/u10_v10_ws10_CONUS404_2000-2019.nc")
    for v in ("u10", "v10", "ws10"):
        link(ROOT / f"templates/{v}_{DOM}.nc", SRC / f"templates/{v}_{DOM}.nc")
    e = era5(1980, 2019)
    write(e.sel(time=slice("1980", "1999")), tr / "predictors/ERA5_1980-1999.nc")
    write(e.sel(time=slice("2000", "2019")), ROOT / f"{DOM}_domain/test/historical/predictors/reanalysis/ERA5_2000-2019.nc")
    g = taiesm1()
    assert np.allclose(g.lat, e.lat) and np.allclose(g.lon, e.lon), "ERA5 and TaiESM1 grids differ"
    g = g.assign_coords(lat=e.lat, lon=e.lon)
    print("TaiESM1 NaN fraction per variable:", {v: round(float(np.isnan(g[v]).mean()), 4) for v in g.data_vars})
    gc = bias_correct(g, e).sel(time=slice("2000", "2019"))
    write(gc, ROOT / f"{DOM}_domain/test/historical/predictors/imperfect/TaiESM1_2000-2019.nc")
    raw = g.sel(time=slice("2000", "2019"))
    print("2000-2019 domain means, ERA5 / TaiESM1 raw / TaiESM1 QM:")
    for v in sorted(g.data_vars):
        es = e[v].sel(time=slice("2000", "2019"))
        print(f"  {v:6s} {float(es.mean()):10.4g} {float(raw[v].mean()):10.4g} {float(gc[v].mean()):10.4g}   "
              f"std {float(es.std()):8.3g} {float(raw[v].std()):8.3g} {float(gc[v].std()):8.3g}")


if __name__ == "__main__":
    main()

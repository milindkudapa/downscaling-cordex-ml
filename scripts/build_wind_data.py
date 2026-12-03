"""Build the US wind dataset from CONUS404 (USGS HyTEST zarr on OSN, anonymous): a 128 x 128 box at 4 km over the
southern Great Plains (centre 37.0N 100.0W), daily targets from the hourly 10 m winds, 100 km predictors from the
daily store. Writes the benchmark layout under --out (use it as CDB_ROOT). Resumable: one cache file per year.

    .venv/bin/python scripts/build_wind_data.py            # 1980-2019, ~300 GB of S3 reads, hours; run in the background

Targets u10, v10 (daily-mean components) and ws10 (daily mean of the hourly speed), m/s. Predictors: daily U10 V10 T2
Q2 PSFC PBLH block-averaged over 25 x 25 cells onto a 16 x 16 grid (1600 km) centred on the box. Static: HGT -> orog.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import xarray as xr

from regions import DOM, R, SFX

SO = dict(anon=True, client_kwargs=dict(endpoint_url="https://usgs.osn.mghpcc.org/"))
HOURLY, DAILY = "s3://hytest/conus404/conus404_hourly.zarr", "s3://hytest/conus404/conus404_daily.zarr"
Y0, X0, N = R["y0"], R["x0"], 128  # region box (scripts/regions.py, WIND_DOMAIN)
K, NC = 25, 16  # 25 x 4 km = 100 km blocks, 16 x 16 of them
R0, C0 = Y0 + N // 2 - K * NC // 2, X0 + N // 2 - K * NC // 2  # predictor region origin
PRED = ["U10", "V10", "T2", "Q2", "PSFC", "PBLH"]
TARGETS = ["u10", "v10", "ws10"]
SPLITS = {"train": (1980, 1999), "test": (2000, 2019)}
ENC = {"zlib": True, "complevel": 1, "dtype": "float32"}


def box(ds):
    return ds.isel(y=slice(Y0, Y0 + N), x=slice(X0, X0 + N))


def region(ds):
    return ds.isel(y=slice(R0, R0 + K * NC), x=slice(C0, C0 + K * NC))


def build_year(y, cache, hr, dy):
    ft, fp = cache / f"{y}_target.nc", cache / f"{y}_pred.nc"
    if ft.exists() and fp.exists():
        return
    t0 = time.time()
    h = box(hr[["U10", "V10"]]).sel(time=str(y)).load()
    tgt = xr.Dataset({"u10": h.U10.resample(time="1D").mean(), "v10": h.V10.resample(time="1D").mean(),
                      "ws10": np.hypot(h.U10, h.V10).resample(time="1D").mean()})
    for v in TARGETS:
        tgt[v].attrs = {"units": "m s-1", "long_name": {"u10": "daily mean 10 m u wind", "v10": "daily mean 10 m v wind",
                                                        "ws10": "daily mean 10 m wind speed (mean of hourly speed)"}[v]}
    d = region(dy[PRED]).sel(time=str(y)).load().drop_vars(["lat", "lon"], errors="ignore")
    coarse = d.coarsen(y=K, x=K).mean().rename({v: v.lower() for v in PRED})  # y/x become block-centre coordinates
    assert tgt.sizes["time"] == coarse.sizes["time"], (tgt.sizes, coarse.sizes)
    coarse = coarse.assign_coords(time=tgt.time)
    tgt.to_netcdf(ft, encoding={v: ENC for v in TARGETS})
    coarse.to_netcdf(fp, encoding={v: ENC for v in coarse.data_vars})
    print(f"{y}: {tgt.sizes['time']} days, {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw/conus404-wind")
    p.add_argument("--years", default="1980-2019")
    args = p.parse_args()
    out = Path(args.out)
    cache = out / f"cache{SFX}"
    cache.mkdir(parents=True, exist_ok=True)
    y0, y1 = map(int, args.years.split("-"))
    hr = xr.open_zarr(HOURLY, storage_options=SO, consolidated=True)
    dy = xr.open_zarr(DAILY, storage_options=SO, consolidated=True)
    for y in range(y0, y1 + 1):
        build_year(y, cache, hr, dy)

    tname = "_".join(TARGETS)
    train = out / f"{DOM}_domain/train/wind"
    for split, (a, b) in SPLITS.items():
        years = range(a, b + 1)
        if not all((cache / f"{y}_pred.nc").exists() for y in years):
            print(f"{split}: years missing, not assembled", flush=True)
            continue
        tgt = xr.open_mfdataset([cache / f"{y}_target.nc" for y in years], combine="by_coords")
        prd = xr.open_mfdataset([cache / f"{y}_pred.nc" for y in years], combine="by_coords")
        if split == "train":
            pdir, tdir = train / "predictors", train / "target"
        else:
            pdir, tdir = out / f"{DOM}_domain/test/historical/predictors/perfect", out / f"{DOM}_domain/test/historical/target"
        pdir.mkdir(parents=True, exist_ok=True)
        tdir.mkdir(parents=True, exist_ok=True)
        prd.to_netcdf(pdir / f"CONUS404_{a}-{b}.nc", encoding={v: ENC for v in prd.data_vars})
        tgt.to_netcdf(tdir / f"{tname}_CONUS404_{a}-{b}.nc", encoding={v: ENC for v in TARGETS})
        print(f"{split}: {tgt.sizes['time']} days written", flush=True)
        if split == "train":
            static = box(dy[["HGT"]]).load().rename({"HGT": "orog"})
            static.to_netcdf(train / "predictors/Static_fields.nc")
            (out / "templates").mkdir(exist_ok=True)
            for v in TARGETS:
                tgt[[v]].isel(time=slice(0, 1)).to_netcdf(out / "templates" / f"{v}_{DOM}.nc")


if __name__ == "__main__":
    main()

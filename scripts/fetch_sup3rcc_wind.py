"""Subset Sup3rCC v0.2.2 (TaiESM1: historical to 2014, SSP2-4.5 after) hourly 10 m wind speed to the CONUS404 wind
box and reduce it to daily means on the box grid (nearest Sup3rCC site per 4 km pixel). Anonymous S3 range reads
with h5py (files are 121 GB each; only the chunks covering the box are read). Resumable: one cache file per year.

    .venv/bin/python scripts/fetch_sup3rcc_wind.py          # 2000-2019 -> data/raw/sup3rcc/ws10_taiesm1_2000-2019.nc
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import s3fs
import xarray as xr

from build_wind_data import DAILY, SO, box
from regions import SFX

BUCKET = "nrel-pds-sup3rcc"
VAR = "windspeed_10m"


def key(y):
    run = "historical" if y <= 2014 else "ssp245"
    return f"{BUCKET}/conus_taiesm1_{run}_r1i1p1f1/v0.2.2/sup3rcc_conus_taiesm1_{run}_r1i1p1f1_wind_{y}.h5"


def nearest_gids(meta_lat, meta_lon, lat, lon):
    """Index of the nearest Sup3rCC site for every box pixel (brute force after a bounding-box pre-filter)."""
    sel = np.where((meta_lat >= lat.min() - 0.1) & (meta_lat <= lat.max() + 0.1)
                   & (meta_lon >= lon.min() - 0.1) & (meta_lon <= lon.max() + 0.1))[0]
    la, lo, c = meta_lat[sel], meta_lon[sel], np.cos(np.deg2rad(lat.mean()))
    flat_lat, flat_lon, out = lat.ravel(), lon.ravel(), np.empty(lat.size, np.int64)
    for i in range(0, lat.size, 512):
        d = (flat_lat[i:i + 512, None] - la) ** 2 + ((flat_lon[i:i + 512, None] - lo) * c) ** 2
        out[i:i + 512] = sel[d.argmin(1)]
    return out.reshape(lat.shape)


def fetch_year(y, gids, fs, threads=16):
    k = key(y)
    local = threading.local()  # one open file per thread: the HDF5 chunk index is read once per thread, not per task

    def handle():
        if not hasattr(local, "f"):
            local.f = h5py.File(fs.open(k, "rb", block_size=2 * 2 ** 20, cache_type="none"), "r")
        return local.f

    f = handle()
    d = f[VAR]
    T, (ct, cs), scale = d.shape[0], d.chunks, float(d.attrs["scale_factor"])
    days = np.array([s[:10] for s in f["time_index"][:].astype(str)])
    uniq = np.unique(gids)
    chunks = np.unique(uniq // cs)
    out = np.empty((T, uniq.size), np.float32)

    def task(c):
        blk = handle()[VAR][:, c * cs:(c + 1) * cs]
        g = uniq[(uniq >= c * cs) & (uniq < (c + 1) * cs)]
        return g, blk[:, g - c * cs]

    with ThreadPoolExecutor(threads) as ex:
        for g, blk in ex.map(task, chunks):
            out[:, np.searchsorted(uniq, g)] = blk / scale
    print(f"{y}: {chunks.size} site chunks", flush=True)
    ud = np.unique(days)
    daily = np.stack([out[days == dd].mean(0) for dd in ud])
    return ud, daily[:, np.searchsorted(uniq, gids.ravel())].reshape(len(ud), *gids.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw/sup3rcc")
    p.add_argument("--years", default="2000-2019")
    args = p.parse_args()
    out = Path(args.out)
    cache = out / f"cache{SFX}"
    cache.mkdir(parents=True, exist_ok=True)
    y0, y1 = map(int, args.years.split("-"))
    grid = box(xr.open_zarr(DAILY, storage_options=SO, consolidated=True)[["lat", "lon"]]).load()
    fs = s3fs.S3FileSystem(anon=True)
    with fs.open(key(y0), "rb", block_size=16 * 2 ** 20) as fo, h5py.File(fo, "r") as f:
        meta = f["meta"][:]
    gids = nearest_gids(meta["latitude"], meta["longitude"], grid.lat.values, grid.lon.values)
    print(f"box -> {np.unique(gids).size} unique Sup3rCC sites", flush=True)
    for y in range(y0, y1 + 1):
        fy = cache / f"{y}.nc"
        if fy.exists():
            continue
        t0 = time.time()
        ud, arr = fetch_year(y, gids, fs)
        ds = xr.Dataset({"ws10": (("time", "y", "x"), arr, {"units": "m s-1", "long_name": "Sup3rCC daily mean 10 m wind speed"})},
                        coords={"time": ud.astype("datetime64[ns]"), **{c: grid[c] for c in ("y", "x", "lat", "lon")}})
        ds.to_netcdf(fy, encoding={"ws10": {"zlib": True, "complevel": 1}})
        print(f"{y}: {len(ud)} days, {(time.time() - t0) / 60:.1f} min", flush=True)
    files = [cache / f"{y}.nc" for y in range(y0, y1 + 1)]
    if all(f.exists() for f in files):
        xr.open_mfdataset(files, combine="by_coords").to_netcdf(out / f"ws10_taiesm1_{y0}-{y1}{SFX}.nc", encoding={"ws10": {"zlib": True, "complevel": 1}})
        print("assembled", flush=True)


if __name__ == "__main__":
    main()

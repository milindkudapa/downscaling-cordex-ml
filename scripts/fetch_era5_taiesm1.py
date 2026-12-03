"""Fetch the 15 pressure-level predictors {q,t,u,v,z}_{500,700,850} as daily means on a 16 x 16 block of the TaiESM1
grid (0.94 x 1.25 deg) around the CONUS404 wind box, from two sources:

  --source era5     ERA5 (CDS, reanalysis-era5-pressure-levels at 00/06/12/18 UTC, one request per month, needs
                    ~/.cdsapirc), averaged to daily and block-averaged onto the TaiESM1 cells. 1980-2019.
  --source wb2      ERA5 from WeatherBench2 (anonymous GCS, 6-hourly at 1.5 deg, interpolated): ~1 min per year.
  --source taiesm1  TaiESM1 r1i1p1f1 day ua va ta hus zg: historical 1980-2014 from the Pangeo CMIP6 zarr store
                    (anonymous GCS) and ssp245 2015-2019, each from Pangeo where present, else from ESGF HTTP (whole files, subset).

Writes data/raw/era5-wind/cache/{era5_<year>,taiesm1_<var>}.nc; resumable. SSL_CERT_FILE is set to the system bundle
(aiohttp in the venv has no CA store).

    .venv/bin/python scripts/fetch_era5_taiesm1.py --source taiesm1
    .venv/bin/python scripts/fetch_era5_taiesm1.py --source era5
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("SSL_CERT_FILE", "/etc/pki/tls/certs/ca-bundle.crt")

import fsspec  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from regions import R, SFX  # noqa: E402

CACHE = Path(f"data/raw/era5-wind/cache{SFX}")
LEVELS = [500, 700, 850]
CMIP = {"ua": "u", "va": "v", "ta": "t", "hus": "q", "zg": "z"}
ERA5 = {"u_component_of_wind": "u", "v_component_of_wind": "v", "temperature": "t", "specific_humidity": "q", "geopotential": "z"}
PANGEO = "https://storage.googleapis.com/cmip6/CMIP6/{mip}/AS-RCEC/TaiESM1/{exp}/r1i1p1f1/day/{var}/gn/{ver}/"
CATALOG = "data/pangeo-cmip6.csv"  # https://storage.googleapis.com/cmip6/pangeo-cmip6.csv
CENTRE = R["centre"]  # box centre, deg N / deg E
AREA = None  # CDS area N W S E covering the 16 x 16 TaiESM1 cells, set in main()
WB2 = "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"


def gcm_grid():
    """The 16 x 16 TaiESM1 cell centres around the box (from the zarr store's coordinates)."""
    ds = open_pangeo("CMIP", "historical", "ua")
    j, i = np.argmin(abs(ds.lat.values - CENTRE[0])), np.argmin(abs(ds.lon.values - CENTRE[1]))
    return ds.lat.values[j - 8:j + 8], ds.lon.values[i - 8:i + 8]


def pangeo_version(exp, var):
    import csv
    for r in csv.DictReader(open(CATALOG)):
        if r["source_id"] == "TaiESM1" and r["experiment_id"] == exp and r["member_id"] == "r1i1p1f1" and r["table_id"] == "day" and r["variable_id"] == var:
            return r["zstore"].rstrip("/").split("/")[-1]
    return None


def open_pangeo(mip, exp, var):
    ver = pangeo_version(exp, var)
    return xr.open_zarr(fsspec.get_mapper(PANGEO.format(mip=mip, exp=exp, var=var, ver=ver)), consolidated=True)


def subset(ds, var, lat, lon, t0, t1):
    da = ds[var].sel(plev=[p * 100 for p in LEVELS], lat=lat, lon=lon).sel(time=slice(t0, t1))
    return da.load()


def esgf_part(exp, var, lat, lon, t0, t1):
    """Download every ESGF file of (exp, var) that overlaps [t0, t1], subset, delete. HTTP replicas are tried in order."""
    import requests
    q = dict(project="CMIP6", source_id="TaiESM1", member_id="r1i1p1f1", table_id="day", variable_id=var, experiment_id=exp,
             type="File", format="application/solr+json", latest="true", distrib="true", limit=500, fields="id,url,title")
    docs = None
    for node in ("esgf.ceda.ac.uk", "esgf.nci.org.au", "esgf-data.dkrz.de"):  # search nodes go down often
        try:
            docs = requests.get(f"https://{node}/esg-search/search", timeout=120, params=q).json()["response"]["docs"]
            if docs:
                break
        except Exception as e:
            print(f"ESGF search {node} failed ({type(e).__name__})", flush=True)
    assert docs, f"no ESGF search node returned files for {exp} {var}"
    files = {}
    for d in docs:
        span = d["title"].rsplit("_", 1)[1][:-3]  # 19800101-19891231
        if span[:4] <= t1[:4] and span[9:13] >= t0[:4]:
            files.setdefault(d["title"], []).extend(u.split("|")[0] for u in d["url"] if u.endswith("HTTPServer"))
    parts = []
    for title, urls in sorted(files.items()):
        tmp = CACHE / f"_esgf_{title}"
        for u in urls:
            try:
                with requests.get(u, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    want = int(r.headers.get("content-length", 0))
                    with open(tmp, "wb") as fo:
                        for blk in r.iter_content(2 ** 24):
                            fo.write(blk)
                assert not want or tmp.stat().st_size == want, f"truncated: {tmp.stat().st_size} of {want} bytes"
                part = subset(xr.open_dataset(tmp), var, lat, lon, t0, t1)  # also proves the file is readable
                break
            except Exception as e:  # next replica
                print(f"{title}: {u.split('/')[2]} failed ({type(e).__name__}: {str(e)[:80]})", flush=True)
        else:
            raise SystemExit(f"{title}: every replica failed")
        parts.append(part)
        tmp.unlink()
    return parts


def fetch_taiesm1(var, lat, lon):
    f = CACHE / f"taiesm1_{var}.nc"
    if f.exists():
        return
    t0 = time.time()
    parts = []
    for mip, exp, a, b in (("CMIP", "historical", "1980-01-01", "2014-12-31"), ("ScenarioMIP", "ssp245", "2015-01-01", "2019-12-31")):
        if pangeo_version(exp, var):
            parts.append(subset(open_pangeo(mip, exp, var), var, lat, lon, a, b))
        else:
            parts += esgf_part(exp, var, lat, lon, a, b)
    da = xr.concat(parts, "time").sortby("time")
    da.to_dataset(name=var).to_netcdf(f)
    print(f"taiesm1 {var}: {da.sizes['time']} days, {(time.time() - t0) / 60:.1f} min", flush=True)


def block_mean(da, lat, lon):
    """ERA5 0.25 deg -> mean over each TaiESM1 cell (bounds halfway between centres)."""
    lon360 = da.longitude % 360
    lb = np.r_[lat[0] - (lat[1] - lat[0]) / 2, (lat[1:] + lat[:-1]) / 2, lat[-1] + (lat[-1] - lat[-2]) / 2]
    ob = np.r_[lon[0] - (lon[1] - lon[0]) / 2, (lon[1:] + lon[:-1]) / 2, lon[-1] + (lon[-1] - lon[-2]) / 2]
    ji = np.digitize(da.latitude.values, lb) - 1
    ii = np.digitize(lon360.values, ob) - 1
    out = np.full(da.shape[:-2] + (len(lat), len(lon)), np.nan, np.float32)
    a = da.values
    for j in range(len(lat)):
        rows = ji == j
        for i in range(len(lon)):
            out[..., j, i] = a[..., rows, :][..., ii == i].mean((-2, -1))
    return out


def fetch_era5_month(y, m):
    """One CDS request per month (a year exceeds the per-request cost limit)."""
    raw = CACHE / f"_era5_{y}{m:02d}.nc"
    if raw.exists():
        return raw
    import cdsapi
    tmp = raw.with_suffix(".part")
    cdsapi.Client(quiet=True).retrieve("reanalysis-era5-pressure-levels", {
        "product_type": ["reanalysis"], "variable": list(ERA5), "year": [str(y)], "month": [f"{m:02d}"],
        "day": [f"{d:02d}" for d in range(1, 32)], "time": ["00:00", "06:00", "12:00", "18:00"],
        "pressure_level": [str(p) for p in LEVELS], "data_format": "netcdf", "download_format": "unarchived", "area": AREA}, str(tmp))
    tmp.rename(raw)
    return raw


def fetch_era5_year(y, lat, lon, ex):
    f = CACHE / f"era5_{y}.nc"
    if f.exists():
        return
    t0 = time.time()
    raws = list(ex.map(lambda m: fetch_era5_month(y, m), range(1, 13)))
    ds = xr.open_mfdataset(raws, combine="by_coords")
    ds = (ds.rename({"valid_time": "time"}) if "valid_time" in ds.dims else ds).load()
    ds = ds.resample(time="1D").mean()
    out = xr.Dataset(coords={"time": ds.time.values, "lat": lat, "lon": lon})
    for short in ERA5.values():
        a = ds[short].sel(pressure_level=LEVELS) if "pressure_level" in ds.dims else ds[short]
        b = block_mean(a, lat, lon)  # [time, level, lat, lon]
        for k, p in enumerate(LEVELS):
            v = b[:, k] / 9.80665 if short == "z" else b[:, k]  # geopotential -> geopotential height (m), as CMIP zg
            out[f"{short}_{p}"] = (("time", "lat", "lon"), v.astype(np.float32))
    out.to_netcdf(f)
    for r in raws:
        r.unlink()
    print(f"era5 {y}: {out.sizes['time']} days, {(time.time() - t0) / 60:.1f} min", flush=True)


def fetch_wb2_year(y, lat, lon, w):
    """ERA5 from WeatherBench2 (anonymous GCS, 6-hourly, 1.5 deg): bilinear onto the TaiESM1 cells, daily mean.
    About a minute per year instead of hours in the CDS queue; fields are smoother than 0.25-deg block means."""
    f = CACHE / f"era5_{y}.nc"
    if f.exists():
        return
    t0 = time.time()
    ds = w[list(ERA5)].sel(time=str(y), level=LEVELS).sortby("latitude")
    ds = ds.sel(latitude=slice(lat[0] - 3, lat[-1] + 3), longitude=slice(lon[0] - 3, lon[-1] + 3)).load()
    ds = ds.interp(latitude=lat, longitude=lon).resample(time="1D").mean()
    out = xr.Dataset(coords={"time": ds.time.values, "lat": lat, "lon": lon})
    for name, short in ERA5.items():
        for p in LEVELS:
            v = ds[name].sel(level=p).transpose("time", "latitude", "longitude").values
            out[f"{short}_{p}"] = (("time", "lat", "lon"), (v / 9.80665 if short == "z" else v).astype(np.float32))
    assert not any(np.isnan(out[v]).any() for v in out.data_vars), "NaN after interpolation"
    out.to_netcdf(f)
    print(f"era5 (wb2) {y}: {out.sizes['time']} days, {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    global AREA
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, choices=["era5", "wb2", "taiesm1"])
    p.add_argument("--years", default="1980-2019")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    lat, lon = gcm_grid()
    np.save(CACHE / "grid_lat.npy", lat)
    np.save(CACHE / "grid_lon.npy", lon)
    AREA = [round(4 * x) / 4 for x in (lat[-1] + 0.75, lon[0] - 360 - 0.75, lat[0] - 0.75, lon[-1] - 360 + 0.75)]
    if args.source == "taiesm1":
        with ThreadPoolExecutor(min(args.workers, 5)) as ex:
            list(ex.map(lambda v: fetch_taiesm1(v, lat, lon), CMIP))
    elif args.source == "wb2":
        y0, y1 = map(int, args.years.split("-"))
        for y in range(y0, y1 + 1):
            for attempt in range(8):  # GCS reads time out now and then
                try:
                    w = xr.open_zarr(fsspec.get_mapper(WB2, client_kwargs={"timeout": __import__("aiohttp").ClientTimeout(total=900)}), consolidated=True)
                    fetch_wb2_year(y, lat, lon, w)
                    break
                except Exception as e:
                    print(f"wb2 {y}: attempt {attempt + 1} failed ({type(e).__name__})", flush=True)
            else:
                raise SystemExit(f"wb2 {y}: giving up")
    else:
        y0, y1 = map(int, args.years.split("-"))
        years = [y for y in range(y0, y1 + 1) if not (CACHE / f"era5_{y}.nc").exists()]
        with ThreadPoolExecutor(args.workers) as ex:  # all months in flight, no barrier at year ends
            futs = {y: [ex.submit(fetch_era5_month, y, m) for m in range(1, 13)] for y in years}
            for y in years:
                for f in futs[y]:
                    f.result()
                fetch_era5_year(y, lat, lon, ex)  # months cached now: only assembles


if __name__ == "__main__":
    main()

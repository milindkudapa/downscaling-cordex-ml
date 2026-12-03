"""Daily-mean observed 10 m wind speed at ASOS/AWOS stations inside the CONUS404 wind box, 2000-2019, from the Iowa
Environmental Mesonet archive (routine hourly METARs, `sknt`). A station-day needs >= 18 hourly reports; a station
needs >= 80% valid days. Each station is matched to its nearest box pixel (must be within 4 km).

    .venv/bin/python scripts/fetch_asos_wind.py      # -> data/raw/asos/ws10_asos_2000-2019.nc  (station, time)

Caveats: ASOS anemometers sit at ~10 m (some AWOS at 8 m) and are sited at airports, so they are a point, not a 4 km
cell average; use the stations for distributional comparisons, which is all a GCM-driven product supports anyway.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from regions import DOM, R, SFX

OUT = Path("data/raw/asos")
BOX = Path(f"data/raw/conus404-wind/templates/ws10_{DOM}.nc")
NETWORKS = R["asos"]
API = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
HEAD = {"User-Agent": "climate-downscaling research script"}


def stations(lat, lon):
    rows = []
    for net in NETWORKS:
        for f in requests.get(f"https://mesonet.agron.iastate.edu/geojson/network/{net}.geojson", headers=HEAD, timeout=60).json()["features"]:
            p, (x, y) = f["properties"], f["geometry"]["coordinates"]
            if (p.get("archive_begin") or "9999") > "2000-01-01":
                continue
            d = (lat - y) ** 2 + ((lon - x) * np.cos(np.deg2rad(y))) ** 2
            j, i = np.unravel_index(d.argmin(), d.shape)
            if np.sqrt(d[j, i]) * 111 <= 4:
                rows.append(dict(sid=p["sid"], name=p.get("sname", ""), lat=y, lon=x, elev=p.get("elevation"), j=j, i=i))
    return pd.DataFrame(rows).drop_duplicates("sid")


def daily(sid):
    r = requests.get(API, headers=HEAD, timeout=600, params=dict(
        station=sid, data="sknt", year1=2000, month1=1, day1=1, year2=2020, month2=1, day2=1, tz="Etc/UTC",
        format="onlycomma", latlon="no", missing="empty", trace="empty", report_type=3))
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["valid"]).dropna(subset=["sknt"])
    s = df.set_index("valid")["sknt"].astype(float) * 0.514444  # knots -> m/s
    s = s.groupby(s.index.floor("h")).mean()  # one report per hour
    g = s.groupby(s.index.floor("D"))
    d = g.mean()[g.count() >= 18]
    return d.reindex(pd.date_range("2000-01-01", "2019-12-31", freq="D"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    box = xr.open_dataset(BOX)
    st = stations(box.lat.values, box.lon.values)
    print(f"{len(st)} stations in the box with archive before 2000", flush=True)
    cols, keep = [], []
    for _, row in st.iterrows():
        f = OUT / f"cache_{row.sid}.csv"
        if not f.exists():
            daily(row.sid).to_csv(f)
            time.sleep(2)  # be gentle with the IEM service
        d = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        frac = d.notna().mean()
        print(f"{row.sid:5s} {row['name'][:24]:24s} valid days {frac:.0%}", flush=True)
        if frac >= 0.8:
            cols.append(d.values)
            keep.append(row)
    k = pd.DataFrame(keep)
    ds = xr.Dataset({"ws10": (("station", "time"), np.array(cols, np.float32), {"units": "m s-1", "long_name": "ASOS daily mean wind speed"})},
                    coords={"station": k.sid.values, "time": pd.date_range("2000-01-01", "2019-12-31", freq="D"),
                            "lat": ("station", k.lat.values), "lon": ("station", k.lon.values),
                            "j": ("station", k.j.values.astype(int)), "i": ("station", k.i.values.astype(int))})
    ds.to_netcdf(OUT / f"ws10_asos_2000-2019{SFX}.nc")
    print(f"kept {len(k)} stations", flush=True)


if __name__ == "__main__":
    main()

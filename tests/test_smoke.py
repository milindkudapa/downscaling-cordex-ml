"""End-to-end check on synthetic data (CPU, a few minutes): fake benchmark tree -> train mean -> train flow ->
predict (val + test files) -> evaluate; once for pr/tasmax on a lat/lon grid (NZ) and once for the US wind targets
u10/v10/ws10 on a projected y/x grid. Run: .venv/bin/python tests/test_smoke.py"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

PROJ = Path(__file__).resolve().parents[1]
T, H = 40, 32


def make_fake(root: Path, wind=False):
    rng = np.random.default_rng(0)
    time = pd.date_range("1997-12-15" if wind else "1979-12-15", periods=T, freq="D")
    if wind:  # projected grid: coarse 16 x 16 at 100 km, fine 32 x 32 at 4 km inside it, 2-D lat/lon on the fine grid
        dom, exp, gcm, period, test_years = "US", "wind", "CONUS404", "1980-1999", "2000-2019"
        cdims, cc = ("y", "x"), {"y": np.arange(16) * 1e5, "x": np.arange(16) * 1e5}
        fy, fx = 7e5 + np.arange(H) * 4e3, 6e5 + np.arange(H) * 4e3
        fc = {"y": fy, "x": fx, "lat": (("y", "x"), 36 + np.add.outer(fy, 0 * fx) / 1.1e5), "lon": (("y", "x"), -100 + np.add.outer(0 * fy, fx) / 0.9e5)}
        pvars = ["U10", "V10", "T2", "Q2", "PSFC", "PBLH"]
        tvars = {"u10": rng.normal(2, 3, (T, H, H)), "v10": rng.normal(0, 3, (T, H, H)), "ws10": rng.gamma(3, 1.5, (T, H, H))}
        units = {"u10": "m s-1", "v10": "m s-1", "ws10": "m s-1"}
    else:
        dom, exp, gcm, period, test_years = "NZ", "ESD_pseudo_reality", "ACCESS-CM2", "1961-1980", "1981-2000"
        cdims, cc = ("lat", "lon"), {"lat": np.arange(-40, -9, 2.0), "lon": np.arange(160, 191, 2.0)}  # crosses the dateline
        fc = {"lat": np.linspace(-34.7, -22.0, H), "lon": np.linspace(166.5, 182.0, H)}
        pvars = [f"{v}_{l}" for v in "qtuvz" for l in (500, 700, 850)]
        pr = rng.gamma(0.5, 5, (T, H, H))
        pr[:, 0, 0] = np.nan
        tvars = {"pr": pr, "tasmax": 290 + 5 * rng.normal(size=(T, H, H))}
        units = {"pr": "mm/day", "tasmax": "K"}
    fdims = ("time",) + cdims

    def predictors(n, t):
        ds = xr.Dataset({v: (fdims, rng.normal(size=(n, 16, 16)).astype("f4")) for v in pvars}, coords={"time": t, **cc})
        ds[pvars[1]][:, 0, 0] = np.nan  # below-terrain gap
        return ds

    tgt = xr.Dataset({v: (fdims, a.astype("f4"), {"units": units[v]}) for v, a in tvars.items()}, coords={"time": time, **fc})
    tname = "_".join(tvars)
    d = root / f"{dom}_domain/train/{exp}"
    (d / "predictors").mkdir(parents=True)
    (d / "target").mkdir()
    predictors(T, time).to_netcdf(d / f"predictors/{gcm}_{period}.nc")
    xr.Dataset({"orog": (cdims, rng.uniform(0, 2000, (H, H)).astype("f4"))}, coords=fc).to_netcdf(d / "predictors/Static_fields.nc")
    tgt.to_netcdf(d / f"target/{tname}_{gcm}_{period}.nc")
    te = root / f"{dom}_domain/test/historical"
    (te / "predictors/perfect").mkdir(parents=True)
    (te / "target").mkdir()
    ttime = pd.date_range(f"{test_years[:4]}-01-01", periods=10)
    predictors(10, ttime).to_netcdf(te / f"predictors/perfect/{gcm}_{test_years}.nc")
    tgt.isel(time=slice(0, 10)).assign_coords(time=ttime).to_netcdf(te / f"target/{tname}_{gcm}_{test_years}.nc")
    (root / "templates").mkdir()
    for v in tvars:
        tgt[[v]].isel(time=slice(0, 1)).to_netcdf(root / "templates" / f"{v}_{dom}.nc")
    return dict(dom=dom, exp=exp, gcm=gcm, tname=tname, train_truth=d / f"target/{tname}_{gcm}_{period}.nc",
                test_truth=te / f"target/{tname}_{gcm}_{test_years}.nc", test_pred=f"{dom}_Domain/{exp}/historical/perfect/Predictions_{tname}_{gcm}_{test_years}.nc")


def run_case(tmp: Path, wind: bool):
    f = make_fake(tmp / "raw", wind)
    env = {**os.environ, "CDB_ROOT": str(tmp / "raw"), "CDB_RUNS": str(tmp / "runs")}

    def run(*a):
        subprocess.run([sys.executable, *a], cwd=PROJ, env=env, check=True)

    common = ["--domain", f["dom"], "--experiment", f["exp"]]
    small = ["--eval-every", "2", "--batch", "4", "--base", "8", "--val-years", "1998" if wind else "1980"]
    run("scripts/train.py", *common, "--stage", "mean", "--steps", "4", *small)
    if not wind:
        run("scripts/train.py", *common, "--stage", "mean", "--fold", "0", "--folds", "2", "--steps", "2", *small)
        assert (tmp / f"runs/{f['dom']}/{f['exp']}/mean_fold0/best.pt").exists()
    run("scripts/train.py", *common, "--stage", "flow", "--steps", "4", *small)
    assert (tmp / f"runs/{f['dom']}/{f['exp']}/flow/best.pt").exists()
    run("scripts/predict.py", *common, "--members", "2", "--steps", "2", "--out", str(tmp / "sub"))
    ds = xr.open_dataset(tmp / "sub" / f["test_pred"])
    v0 = f["tname"].split("_")[0]
    assert ds[v0].dims[:2] == ("member", "time") and ds.sizes["member"] == 2 and ds.sizes["time"] == 10
    assert all(np.isfinite(ds[v].values).all() for v in ds.data_vars)
    if wind:
        assert ds.ws10.dims == ("member", "time", "y", "x") and (ds.ws10.values >= 0).all() and "lat" in ds.coords
    else:
        assert ds.pr.dims == ("member", "time", "lat", "lon") and (ds.pr.values >= 0).all() and ds.tasmax.attrs.get("units") == "K"
        run("scripts/predict.py", *common, "--members", "2", "--steps", "2", "--out", str(tmp / "sub"), "--val")
        run("scripts/predict.py", *common, "--deterministic", "--out", str(tmp / "sub_det"), "--only", "perfect")
        det = xr.open_dataset(tmp / "sub_det" / f["test_pred"])
        assert det.pr.dims == ("time", "lat", "lon")
        val = tmp / f"sub/{f['dom']}_Domain/{f['exp']}/val/Predictions_{f['tname']}_{f['gcm']}_val.nc"
        run("scripts/evaluate.py", "--pred", str(val), "--truth", str(f["train_truth"]), "--skip", "cdd")
        m = json.loads(Path(str(val) + ".metrics.json").read_text())
        assert m["n_members"] == 2 and m["n_days"] == 23 and np.isfinite(m["pr_crps"]) and np.isfinite(m["tasmax_rmse"])
    pred = tmp / "sub" / f["test_pred"]
    run("scripts/evaluate.py", "--pred", str(pred), "--truth", str(f["test_truth"]), "--skip", "cdd")
    m = json.loads(Path(str(pred) + ".metrics.json").read_text())
    assert m["n_days"] == 10 and np.isfinite(m[f"{v0}_rmse"]) and np.isfinite(m[f"{v0}_crps"])
    print(f"smoke test ({'wind' if wind else 'pr/tasmax'}) passed:", {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})


def main():
    for wind in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            run_case(Path(tmp), wind)


if __name__ == "__main__":
    main()

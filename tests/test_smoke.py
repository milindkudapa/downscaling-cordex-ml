"""End-to-end check on synthetic data (CPU, about a minute): fake benchmark tree -> train mean -> train flow ->
predict (val + test files) -> evaluate. Run: .venv/bin/python tests/test_smoke.py"""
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


def make_fake(root: Path):
    rng = np.random.default_rng(0)
    lat_c, lon_c = np.arange(-40, -9, 2.0), np.arange(160, 191, 2.0)  # 16 x 16, crosses the dateline
    lat_f, lon_f = np.linspace(-34.7, -22.0, H), np.linspace(166.5, 182.0, H)
    time = pd.date_range("1979-12-15", periods=T, freq="D")

    def predictors(n, t):
        ds = xr.Dataset({f"{v}_{l}": (("time", "lat", "lon"), rng.normal(size=(n, 16, 16)).astype("f4"))
                         for v in "qtuvz" for l in (500, 700, 850)}, coords={"time": t, "lat": lat_c, "lon": lon_c})
        ds["t_850"][:, 0, 0] = np.nan  # below-terrain gap
        return ds

    pr = rng.gamma(0.5, 5, (T, H, H)).astype("f4")
    pr[:, 0, 0] = np.nan
    tas = (290 + 5 * rng.normal(size=(T, H, H))).astype("f4")
    tgt = xr.Dataset({"pr": (("time", "lat", "lon"), pr, {"units": "mm/day"}),
                      "tasmax": (("time", "lat", "lon"), tas, {"units": "K"})},
                     coords={"time": time, "lat": lat_f, "lon": lon_f})
    d = root / "NZ_domain/train/ESD_pseudo_reality"
    (d / "predictors").mkdir(parents=True)
    (d / "target").mkdir()
    predictors(T, time).to_netcdf(d / "predictors/ACCESS-CM2_1961-1980.nc")
    xr.Dataset({"orog": (("lat", "lon"), rng.uniform(0, 2000, (H, H)).astype("f4"))},
               coords={"lat": lat_f, "lon": lon_f}).to_netcdf(d / "predictors/Static_fields.nc")
    tgt.to_netcdf(d / "target/pr_tasmax_ACCESS-CM2_1961-1980.nc")
    te = root / "NZ_domain/test/historical/predictors/perfect"
    te.mkdir(parents=True)
    predictors(10, pd.date_range("1981-01-01", periods=10)).to_netcdf(te / "ACCESS-CM2_1981-2000.nc")
    (root / "templates").mkdir()
    for v in ("pr", "tasmax"):
        tgt[[v]].isel(time=slice(0, 1)).to_netcdf(root / "templates" / f"{v}_NZ.nc")
    return d / "target/pr_tasmax_ACCESS-CM2_1961-1980.nc"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        truth = make_fake(tmp / "raw")
        env = {**os.environ, "CDB_ROOT": str(tmp / "raw"), "CDB_RUNS": str(tmp / "runs")}

        def run(*a):
            subprocess.run([sys.executable, *a], cwd=PROJ, env=env, check=True)

        common = ["--domain", "NZ", "--experiment", "ESD_pseudo_reality"]
        run("scripts/train.py", *common, "--stage", "mean", "--steps", "4", "--eval-every", "2", "--batch", "4", "--base", "8", "--val-years", "1980")
        run("scripts/train.py", *common, "--stage", "mean", "--fold", "0", "--folds", "2", "--steps", "2", "--eval-every", "2", "--batch", "4", "--base", "8", "--val-years", "1980")
        assert (tmp / "runs/NZ/ESD_pseudo_reality/mean_fold0/best.pt").exists()
        run("scripts/train.py", *common, "--stage", "flow", "--steps", "4", "--eval-every", "2", "--batch", "4", "--base", "8", "--val-years", "1980")
        assert (tmp / "runs/NZ/ESD_pseudo_reality/flow/best.pt").exists()
        run("scripts/predict.py", *common, "--members", "2", "--steps", "2", "--out", str(tmp / "sub"), "--val")
        run("scripts/predict.py", *common, "--members", "2", "--steps", "2", "--out", str(tmp / "sub"))
        run("scripts/predict.py", *common, "--deterministic", "--out", str(tmp / "sub_det"), "--only", "perfect")
        val = tmp / "sub/NZ_Domain/ESD_pseudo_reality/val/Predictions_pr_tasmax_ACCESS-CM2_val.nc"
        test = tmp / "sub/NZ_Domain/ESD_pseudo_reality/historical/perfect/Predictions_pr_tasmax_ACCESS-CM2_1981-2000.nc"
        ds = xr.open_dataset(test)
        assert ds.pr.dims == ("member", "time", "lat", "lon") and ds.sizes["member"] == 2 and ds.sizes["time"] == 10
        assert np.isfinite(ds.pr.values).all() and (ds.pr.values >= 0).all() and ds.tasmax.attrs.get("units") == "K"
        det = xr.open_dataset(tmp / "sub_det" / test.relative_to(tmp / "sub"))
        assert det.pr.dims == ("time", "lat", "lon")
        run("scripts/evaluate.py", "--pred", str(val), "--truth", str(truth), "--skip", "cdd")
        m = json.loads(Path(str(val) + ".metrics.json").read_text())
        assert m["n_members"] == 2 and m["n_days"] == 23 and np.isfinite(m["pr_crps"]) and np.isfinite(m["tasmax_rmse"])
        print("smoke test passed:", {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()

"""Score a prediction file against truth: official CORDEX-ML-Bench diagnostics, reduced to one number per metric the
way the paper's scorecards do (sqrt of the spatial mean square; member handling from cordex-bench-eval), plus fair
CRPS, spread and ensemble-mean RMSE for ensembles.

    python scripts/evaluate.py --pred data/submissions/resflow/NZ_Domain/ESD_pseudo_reality/val/Predictions_pr_tasmax_ACCESS-CM2_val.nc \
        --truth data/raw/cordex-ml-bench/NZ_domain/train/ESD_pseudo_reality/target/pr_tasmax_ACCESS-CM2_1961-1980.nc

Prints a table and writes <pred>.metrics.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from downscaling import data as D
from downscaling.bench_eval import diagnostics as dg
from downscaling.bench_eval import indices as ix
from downscaling.flow import crps


def _rms(ds, var):
    """sqrt(mean(map**2)) over finite pixels: the reduction used for the paper's scorecards (final_scorecard.load_scalar)."""
    v = ds[var].values.astype(float).ravel()
    return float(np.sqrt(np.mean(v[np.isfinite(v)] ** 2)))


def _bias(index_fn):
    return lambda a, b, var: _rms(dg.bias_index(a, b, index_fn, var=var), var)


# name: (variable, member handling, fn(truth, pred, var) -> scalar). Member handling follows cordex-bench-eval
# configs/metrics.json: "mean" = score the ensemble mean, "member5" = score 5 members and average, "one" = one member.
OFFICIAL = {
    "pr_rmse": ("pr", "mean", lambda a, b, v: _rms(dg.rmse(a, b, v, dim="time"), v)),
    "pr_mean_bias": ("pr", "mean", _bias(ix.mean)),
    "pr_sdii_bias": ("pr", "member5", _bias(ix.sdii)),
    "pr_rx1day_bias": ("pr", "member5", _bias(ix.rx1day)),
    "pr_cdd_bias": ("pr", "one", _bias(ix.cdd)),
    "pr_ralsd": ("pr", "one", lambda a, b, v: dg.ralsd(*dg.psd(a, b, v))),
    "tasmax_rmse": ("tasmax", "mean", lambda a, b, v: _rms(dg.rmse(a, b, v, dim="time"), v)),
    "tasmax_mean_bias": ("tasmax", "mean", _bias(ix.mean)),
    "tasmax_txx_bias": ("tasmax", "member5", _bias(ix.txx)),
    "tasmax_su_bias": ("tasmax", "one", _bias(ix.su)),
    "tasmax_iav_bias": ("tasmax", "one", _bias(ix.interannual_var)),
    "tasmax_ralsd": ("tasmax", "one", lambda a, b, v: dg.ralsd(*dg.psd(a, b, v))),
}


def align(pred, truth):
    """Subset truth to the prediction dates and give both the same coordinates (calendars/dtypes may differ)."""
    keep = np.isin(D.dates(truth), D.dates(pred))
    truth = truth.isel(time=keep)
    assert len(truth.time) == len(pred.time), (len(truth.time), len(pred.time))
    pred = pred.drop_vars([c for c in pred.coords if c not in pred.dims])
    pred = pred.assign_coords({d: truth[d] for d in truth.dims if d in pred.dims and d != "time"})
    truth = truth.assign_coords(time=pred.time)
    return pred, truth


def ensemble_metrics(pred, truth, chunk=100):
    """Fair CRPS, mean ensemble spread and ensemble-mean RMSE per variable, masked where truth is NaN."""
    out = {}
    for v in D.TARGETS:
        c_sum = s_sum = e_sum = n = 0.0
        for i in range(0, len(pred.time), chunk):
            s = torch.from_numpy(pred[v].isel(time=slice(i, i + chunk)).values.astype(np.float32))  # [M,t,H,W]
            y = torch.from_numpy(truth[v].isel(time=slice(i, i + chunk)).values.astype(np.float32))
            mask = torch.isfinite(y).float()
            y = torch.nan_to_num(y)
            c_sum += (crps(s, y) * mask).sum().item()
            s_sum += (s.std(0, unbiased=True) * mask).sum().item()
            e_sum += (((s.mean(0) - y) ** 2) * mask).sum().item()
            n += mask.sum().item()
        out[f"{v}_crps"] = c_sum / n
        out[f"{v}_spread"] = s_sum / n
        out[f"{v}_ensmean_rmse"] = (e_sum / n) ** 0.5
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--skip", default="", help="comma list of official metrics to skip (cdd is slow)")
    args = p.parse_args()
    pred = xr.open_dataset(args.pred)
    truth = xr.open_dataset(args.truth).drop_vars(D._DROP, errors="ignore")
    if truth["pr"].attrs.get("units", "").startswith("kg"):
        truth["pr"] = truth["pr"] * 86400.0
    pred, truth = align(pred, truth)
    members = [pred.isel(member=m) for m in pred.member.values] if "member" in pred.dims else [pred]
    handling = {"mean": [pred.mean("member")] if len(members) > 1 else members, "member5": members[:5], "one": members[:1]}
    skip = set(args.skip.split(",")) - {""}
    res = {"n_members": len(members), "n_days": int(len(pred.time))}
    for name, (var, how, fn) in OFFICIAL.items():
        if name in skip or name.split("_", 1)[1].rsplit("_", 1)[0] in skip:
            continue
        res[name] = float(np.mean([fn(truth[[var]], m[[var]], var) for m in handling[how]]))
    if len(members) > 1:
        res.update(ensemble_metrics(pred, truth))
    for k, v in res.items():
        print(f"{k:24s} {v:.4f}" if isinstance(v, float) else f"{k:24s} {v}")
    Path(args.pred + ".metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

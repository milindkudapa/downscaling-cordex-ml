"""Write CORDEX-ML-Bench prediction files for one domain/experiment.

    python scripts/predict.py --domain NZ --experiment ESD_pseudo_reality          # 10-member ensemble for every test file
    python scripts/predict.py --domain NZ --experiment ESD_pseudo_reality --val    # held-out training years, for scripts/evaluate.py
    python scripts/predict.py ... --deterministic                                  # mean model only (no member dim)

Output: <out>/<DOMAIN>_Domain/<experiment>/<period>/<condition>/Predictions_<targets>_<GCM>_<years>.nc (targets
joined by "_", e.g. pr_tasmax), coordinates
taken from the official templates. With --val the file is <out>/<DOMAIN>_Domain/<experiment>/val/Predictions_pr_tasmax_<GCM>_val.nc.
Default <out> = data/submissions/<name>; zip that directory for a submission.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from downscaling import data as D
from downscaling.flow import sample
from downscaling.unet import make_net


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", required=True, choices=sorted(D.TRAIN_GCM))
    p.add_argument("--experiment", required=True, choices=sorted(D.TRAIN_PERIOD))
    p.add_argument("--runs", help="default data/runs/<domain>/<experiment>")
    p.add_argument("--out")
    p.add_argument("--name", help="submission name (default res<flow>, or detmean with --deterministic)")
    p.add_argument("--flow", default="flow", help="flow run subdir under --runs, e.g. flow_xfit")
    p.add_argument("--members", type=int, default=10)
    p.add_argument("--steps", type=int, default=32, help="Heun steps")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--val", action="store_true")
    p.add_argument("--only", help="substring filter on test file paths")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = Path(args.runs or D.RUNS / args.domain / args.experiment)
    name = args.name or ("detmean" if args.deterministic else "res" + args.flow)
    out = Path(args.out or D._PROJ / "data/submissions" / name) / f"{args.domain}_Domain" / args.experiment

    mck = torch.load(runs / "mean/best.pt", map_location=dev, weights_only=False)
    st = mck["stats"]
    n_x, hw = len(st["x_names"]), mck["hw"]
    names_y = st.get("y_names", list(D.TARGETS))
    n_y, prefix = len(names_y), "Predictions_" + "_".join(names_y)
    condr = D.Conditioner(mck["grid"], mck["orog"]).to(dev)
    mean_net = make_net("mean", n_x, hw, mck["args"]["base"], n_y).to(dev)
    mean_net.load_state_dict(mck["net"])
    mean_net.eval()
    flow_net, res_std, M = None, None, 1
    if not args.deterministic:
        fck = torch.load(runs / args.flow / "best.pt", map_location=dev, weights_only=False)
        flow_net = make_net("flow", n_x, hw, fck["args"]["base"], n_y).to(dev)
        flow_net.load_state_dict(fck["net"])
        flow_net.eval()
        res_std, M = fck["res_std"].to(dev), args.members
    templates = {v: xr.open_dataset(D.ROOT / "templates" / f"{v}_{args.domain}.nc") for v in names_y}
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    if args.val:
        gcm, period = D.TRAIN_GCM[args.domain], D.TRAIN_PERIOD[args.experiment]
        src = D.TRAIN_SOURCE.get(args.experiment, gcm)
        jobs = [(D.experiment_dir(args.domain, args.experiment) / f"predictors/{src}_{period}.nc",
                 out / "val" / f"{prefix}_{gcm}_val.nc")]
    else:
        jobs = [(f, out / f.parts[-4] / f.parts[-2] / f"{prefix}_{f.name}")
                for f in D.test_files(args.domain) if not args.only or args.only in str(f)]

    for src, dst in jobs:
        x, names, ds = D.open_predictors(src)
        assert names == st["x_names"], (names, st["x_names"])
        if args.val:
            years = np.array([int(s[:4]) for s in D.dates(ds)])
            keep = np.isin(years, [int(v) for v in mck["args"]["val_years"].split(",")])
            x, ds = x[keep], ds.isel(time=keep)
        xn = D.norm_x(torch.from_numpy(x), st)
        T = len(xn)
        H, W = condr.orog.shape[-2:]
        preds = np.empty((M, T, n_y, H, W), np.float32)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for i in range(0, T, args.batch):
                cond, ctx = condr(xn[i:i + args.batch].to(dev))
                mu = mean_net(cond, ctx).float()
                for m in range(M):
                    yn = mu if flow_net is None else mu + res_std * sample(flow_net, torch.cat([cond, mu], 1), ctx, args.steps, out_ch=n_y, generator=gen)
                    preds[m, i:i + args.batch] = D.denorm_y(yn, st).cpu().numpy()
        write(preds, ds["time"], templates, dst, names_y, deterministic=args.deterministic)
        print(f"wrote {dst}  ({T} days, {M} member(s))", flush=True)


def write(preds, time, templates, dst, names, deterministic):
    """preds [M,T,len(names),H,W] -> NetCDF with the template's spatial coordinates and variable attributes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = xr.Dataset()
    for k, v in enumerate(names):
        tpl = templates[v]
        sdims = tpl[v].dims[-2:]
        arr = preds[0, :, k] if deterministic else preds[:, :, k]
        dims = (("time",) if deterministic else ("member", "time")) + sdims
        out[v] = xr.DataArray(arr, dims=dims, attrs={k: a for k, a in tpl[v].attrs.items() if k != "grid_mapping"})
        out = out.assign_coords({c: tpl.coords[c] for c in tpl.coords if "time" not in tpl[c].dims})
    out = out.assign_coords(time=time)
    if not deterministic:
        out = out.assign_coords(member=np.arange(preds.shape[0]))
    out.to_netcdf(dst, encoding={v: {"zlib": True, "complevel": 1, "dtype": "float32"} for v in names})


if __name__ == "__main__":
    main()

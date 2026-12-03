"""Like-for-like comparison on the US wind box, 2000-2019, daily-mean 10 m wind speed:

  Sup3rCC TaiESM1          Sup3rCC v0.2.2 driven by TaiESM1 (historical, SSP2-4.5 from 2015), QDM bias-corrected
  this model: TaiESM1-driven     our wind_era5 model driven by the same TaiESM1 run (quantile-mapped to ERA5)
  this model: ERA5-driven        the same model driven by ERA5 (the only product that follows the historical weather)
  this model: CONUS404 inputs    the earlier `wind` model fed coarsened CONUS404 (upper bound, if present)

against two references: CONUS404 on the 4 km box (gridded climatology) and ASOS stations (independent point
observations). GCM-driven products are climate realisations, so only distributional statistics are compared; the
ERA5-driven run is also scored day by day (scripts/evaluate.py). Writes figs/wind_*.png and figs/wind_stats.json.

    .venv/bin/python scripts/compare_sup3rcc.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures import ranks, spec  # noqa: E402
from regions import DOM, R, SFX  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
D, O = PROJ / "data", PROJ / "figs"
TRUTH = D / f"raw/conus404-wind/{DOM}_domain/test/historical/target/u10_v10_ws10_CONUS404_2000-2019.nc"
ASOS = D / f"raw/asos/ws10_asos_2000-2019{SFX}.nc"
SUB = D / f"submissions/resflow_xfit/{DOM}_Domain"
PRE = f"wind{SFX}"  # figure / stats file prefix
PRODUCTS = {  # name: (path, has member dim)
    "Sup3rCC TaiESM1": (D / f"raw/sup3rcc/ws10_taiesm1_2000-2019{SFX}.nc", False),
    "this model: TaiESM1-driven": (SUB / "wind_era5/historical/imperfect/Predictions_u10_v10_ws10_TaiESM1_2000-2019.nc", True),
    "this model: ERA5-driven": (SUB / "wind_era5/historical/reanalysis/Predictions_u10_v10_ws10_ERA5_2000-2019.nc", True),
    "this model: CONUS404 inputs": (SUB / "wind/historical/perfect/Predictions_u10_v10_ws10_CONUS404_2000-2019.nc", True),
}
STYLE = {"CONUS404 (truth)": "k-", "Sup3rCC TaiESM1": "C3-", "this model: TaiESM1-driven": "C0-", "this model: ERA5-driven": "C2-",
         "this model: CONUS404 inputs": "C7:", "ASOS stations": "k--"}


def weibull(v):
    from scipy.stats import weibull_min
    v = v[np.isfinite(v) & (v > 0)]
    k, _, c = weibull_min.fit(v, floc=0)
    return float(k), float(c)


def annmax(a, years):
    return np.stack([a[years == y].max(0) for y in np.unique(years)])


def load(path, member):
    ds = xr.open_dataset(path)
    a = ds.ws10.isel(member=0) if member else ds.ws10  # one member: a single realisation, like Sup3rCC
    return a.values.astype("f4"), ds.time.dt.year.values, ds.time.dt.month.values


def grid_stats(a, yr, truth_mean, truth_am):
    m = a.mean(0)
    am = annmax(a, yr).mean(0)
    s = {"mean": float(a.mean()), "std": float(a.std()), "p99": float(np.percentile(a, 99)), "p999": float(np.percentile(a, 99.9)),
         "mean_map_bias_rms": float(np.sqrt(np.mean((m - truth_mean) ** 2))), "mean_map_corr": float(np.corrcoef(m.ravel(), truth_mean.ravel())[0, 1]),
         "annmax_mean": float(am.mean()), "annmax_map_bias_rms": float(np.sqrt(np.mean((am - truth_am) ** 2)))}
    s["weibull_k"], s["weibull_c"] = weibull(a[::7].ravel())
    return s


def station_stats(a, st):
    """per-station climatology of a product at the station pixels vs ASOS"""
    x = a[:, st.j.values, st.i.values]  # [T, n_station]
    obs = st.ws10.values.T  # [T, n_station]
    om, xm = np.nanmean(obs, 0), x.mean(0)
    op, xp = np.nanpercentile(obs, 99, 0), np.percentile(x, 99, 0)
    return {"stations_mean_bias": float(np.mean(xm - om)), "stations_mean_bias_rms": float(np.sqrt(np.mean((xm - om) ** 2))),
            "stations_mean_corr": float(np.corrcoef(xm, om)[0, 1]), "stations_p99_bias": float(np.mean(xp - op))}, xm


def main():
    O.mkdir(exist_ok=True)
    tru = xr.open_dataset(TRUTH)
    T = tru.ws10.values.astype("f4")
    ty, tm = tru.time.dt.year.values, tru.time.dt.month.values
    runs = {"CONUS404 (truth)": (T, ty, tm)}
    runs.update({n: load(p, m) for n, (p, m) in PRODUCTS.items() if p.exists()})
    missing = [n for n, (p, _) in PRODUCTS.items() if not p.exists()]
    if missing:
        print("not found, skipped:", missing, flush=True)
    truth_mean, truth_am = T.mean(0), annmax(T, ty).mean(0)
    st = xr.open_dataset(ASOS) if ASOS.exists() else None
    site = None
    if "site" in R:  # nearest box pixel to the wind farm
        d2 = (tru.lat.values - R["site"][1]) ** 2 + ((tru.lon.values - R["site"][2]) * np.cos(np.deg2rad(R["site"][1]))) ** 2
        site = np.unravel_index(d2.argmin(), d2.shape)
    out, smeans = {}, {}
    for name, (a, yr, mo) in runs.items():
        out[name] = grid_stats(a, yr, truth_mean, truth_am)
        if st is not None:
            s, smeans[name] = station_stats(a, st)
            out[name].update(s)
        if site is not None:
            x = a[:, site[0], site[1]]
            k, c = weibull(x)
            out[name].update({"site_mean": float(x.mean()), "site_p99": float(np.percentile(x, 99)), "site_weibull_k": k,
                              "site_annmax_mean": float(np.mean([x[yr == y].max() for y in np.unique(yr)]))})
        print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    if st is not None:
        o = st.ws10.values[np.isfinite(st.ws10.values)]
        out["ASOS stations"] = {"n_stations": int(st.sizes["station"]), "mean": float(o.mean()), "p99": float(np.percentile(o, 99))}
        out["ASOS stations"]["weibull_k"], out["ASOS stations"]["weibull_c"] = weibull(o)

    # 1. mean maps and biases vs CONUS404
    names = list(runs)
    fig, ax = plt.subplots(2, len(names), figsize=(4.1 * len(names), 7.6), constrained_layout=True, squeeze=False)
    for c, name in enumerate(names):
        a = runs[name][0]
        im = ax[0, c].imshow(a.mean(0), origin="lower", cmap="viridis", vmin=2, vmax=6)
        ax[0, c].set(title=f"{name}\nmean ws10", xticks=[], yticks=[])
        im2 = ax[1, c].imshow(a.mean(0) - truth_mean, origin="lower", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
        ax[1, c].set(title=f"bias vs CONUS404 (RMS {out[name]['mean_map_bias_rms']:.2f})", xticks=[], yticks=[])
        if st is not None:
            ax[0, c].scatter(st.i, st.j, s=8, c="w", edgecolors="k", linewidths=0.4)
        if site is not None:
            ax[0, c].scatter(site[1], site[0], s=90, marker="*", c="r", edgecolors="k", linewidths=0.5)
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="m/s")
    fig.colorbar(im2, ax=ax[1], shrink=0.8, label="m/s")
    fig.suptitle(f"Daily-mean 10 m wind speed 2000-2019, {R['name']} box (dots: ASOS stations, star: wind farm)")
    fig.savefig(O / f"{PRE}_1_mean_maps.png", dpi=110)
    plt.close(fig)

    # 2. distributions, quantiles, spectra, seasonal cycle (gridded)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    bins = np.linspace(0, 20, 81)
    q = np.linspace(0.5, 0.9999, 300)
    for name, (a, yr, mo) in runs.items():
        sty = STYLE[name]
        h, _ = np.histogram(a[::3].ravel(), bins, density=True)
        ax[0, 0].semilogy(0.5 * (bins[1:] + bins[:-1]), h, sty, label=f"{name} (k={out[name]['weibull_k']:.2f})")
        ax[0, 1].plot(1 / (1 - q), np.quantile(a[::3, ::2, ::2], q), sty, label=name)
        s = spec(a[::20])
        ax[1, 0].loglog(np.arange(1, len(s) + 1), s, sty, label=name)
        ax[1, 1].plot(np.arange(1, 13), [a[mo == m].mean() for m in range(1, 13)], sty, marker=".", label=name)
    ax[0, 0].set(title="PDF of daily-mean ws10 (all pixels)", xlabel="m/s", ylabel="density")
    ax[0, 1].set(title="upper quantiles", xscale="log", xlabel="return level 1/(1-q), pixel-days", ylabel="m/s")
    ax[1, 0].set(title="spatial power spectrum", xlabel="wavenumber")
    ax[1, 1].set(title="seasonal cycle (box mean)", xlabel="month", ylabel="m/s")
    for a_ in ax.ravel():
        a_.legend(fontsize=8)
    fig.savefig(O / f"{PRE}_2_distributions.png", dpi=110)
    plt.close(fig)

    # 3. stations: per-station mean speed, pooled PDF
    if st is not None:
        obs = st.ws10.values
        om = np.nanmean(obs, 1)
        fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for name, xm in smeans.items():
            ax[0].scatter(om, xm, s=14, c=STYLE[name].rstrip("-:."), label=f"{name} (bias {out[name]['stations_mean_bias']:+.2f}, r={out[name]['stations_mean_corr']:.2f})")
            a = runs[name][0][:, st.j.values, st.i.values].ravel()
            h, _ = np.histogram(a, bins, density=True)
            ax[1].semilogy(0.5 * (bins[1:] + bins[:-1]), h, STYLE[name], label=name)
        lim = [min(om.min(), 2), max(om.max(), 7)]
        ax[0].plot(lim, lim, "k:", lw=0.8)
        ax[0].set(title=f"mean wind speed at {len(om)} ASOS stations, 2000-2019", xlabel="ASOS (m/s)", ylabel="product at station pixel (m/s)")
        h, _ = np.histogram(obs[np.isfinite(obs)], bins, density=True)
        ax[1].semilogy(0.5 * (bins[1:] + bins[:-1]), h, STYLE["ASOS stations"], lw=2, label="ASOS stations")
        ax[1].set(title="PDF of daily-mean speed at the stations", xlabel="m/s", ylim=(1e-6, None))
        for a_ in ax:
            a_.legend(fontsize=8)
        fig.savefig(O / f"{PRE}_3_stations.png", dpi=110)
        plt.close(fig)

    # 5. the wind-farm pixel: distribution and seasonal cycle
    if site is not None:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
        sb = np.linspace(0, 16, 49)
        for name, (a, yr, mo) in runs.items():
            x = a[:, site[0], site[1]]
            h, _ = np.histogram(x, sb, density=True)
            ax[0].plot(0.5 * (sb[1:] + sb[:-1]), h, STYLE[name], label=f"{name} (mean {x.mean():.2f}, p99 {np.percentile(x, 99):.1f})")
            ax[1].plot(np.arange(1, 13), [x[mo == m].mean() for m in range(1, 13)], STYLE[name], marker=".", label=name)
        ax[0].set(title=f"{R['site'][0]}: PDF of daily-mean 10 m speed, 2000-2019", xlabel="m/s", ylabel="density")
        ax[1].set(title="seasonal cycle at the site", xlabel="month", ylabel="m/s")
        for a_ in ax:
            a_.legend(fontsize=8)
        fig.savefig(O / f"{PRE}_5_site.png", dpi=110)
        plt.close(fig)

    # 4. calibration of the ERA5-driven ensemble (the only one comparable day by day)
    p = PRODUCTS["this model: ERA5-driven"][0]
    if p.exists():
        ours = xr.open_dataset(p)
        rng = np.random.default_rng(0)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
        for a_, v in zip(ax, ("u10", "v10", "ws10")):
            E = ours[v].values.astype("f4")
            t = tru[v].sel(time=ours.time).values.astype("f4") if len(tru.time) != len(ours.time) else tru[v].values.astype("f4")
            pix = rng.choice(t[0].size, 3000, replace=False)
            r = ranks(E.reshape(E.shape[0], E.shape[1], -1)[:, :, pix], t.reshape(len(t), -1)[:, pix], rng)
            h = np.bincount(r.ravel(), minlength=E.shape[0] + 1) / r.size
            a_.step(np.arange(len(h)), h, "C2", where="mid")
            a_.axhline(1 / (E.shape[0] + 1), color="k", lw=0.8, ls="--")
            a_.set(title=f"{v} rank histogram, ERA5-driven", xlabel="rank of truth among members", ylim=(0, None))
        fig.savefig(O / f"{PRE}_4_rank_hist.png", dpi=110)
        plt.close(fig)
        mfile = Path(str(p) + ".metrics.json")
        if mfile.exists():
            out["this model: ERA5-driven, day-by-day vs CONUS404"] = json.loads(mfile.read_text())
    (O / f"{PRE}_stats.json").write_text(json.dumps(out, indent=1))
    print("wrote", sorted(x.name for x in O.glob(f"{PRE}_[0-9s]*")))


if __name__ == "__main__":
    main()

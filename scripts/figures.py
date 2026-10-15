"""Result figures for ESD_pseudo_reality, test historical/perfect (train GCM, 1981-2000), all domains.
Reads data/submissions/{detmean,resflow,resflow_xfit}, the test targets and the flow run logs. Writes figs/*.png.
    .venv/bin/python scripts/figures.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import xarray as xr
from evaluate import align

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
D, O = PROJ / "data", PROJ / "figs"
GCM = {"NZ": "ACCESS-CM2", "SA": "ACCESS-CM2", "ALPS": "CNRM-CM5"}
V = ("pr", "tasmax")
KEYS = ["pr_rmse", "pr_mean_bias", "pr_sdii_bias", "pr_rx1day_bias", "pr_ralsd",
        "tasmax_rmse", "tasmax_mean_bias", "tasmax_txx_bias", "tasmax_ralsd"]
REF = {  # paper Figs. 11-12, cross-validation column per domain
    "NZ": {"DetUNet": [6.35, .64, 2.03, 23.6, 17.5, .93, .27, .83, .68], "FlowMatching-v1": [6.14, .49, 1.06, 13.2, 2.95, .99, .28, .62, .17],
           "RCMGEM-mv-orog": [5.58, .14, .34, 7.97, .32, .85, .15, .34, .10]},
    "SA": {"DetUNet": [9.24, .87, 3.21, 48.2, 279, 1.54, .23, .85, 2.69], "FlowMatching-v1": [9.25, .74, 2.09, 25.6, .76, 1.40, .32, .59, .08],
           "RCMGEM-mv-orog": [8.64, .43, 1.87, 31.9, 4.01, 1.29, .11, .34, .020]},
    "ALPS": {"DetUNet": [4.59, .66, 1.43, 10.7, 72.5, 1.37, .32, 1.08, 13.1], "FlowMatching-v1": [4.37, .48, 1.15, 12.2, .43, 1.46, .48, .73, 1.35],
             "RCMGEM-mv-orog": [3.74, .16, .42, 6.29, .09, 1.26, .11, .42, .025]},
}


def path(sub, dom):
    return D / "submissions" / sub / f"{dom}_Domain/ESD_pseudo_reality/historical/perfect/Predictions_pr_tasmax_{GCM[dom]}_1981-2000.nc"


def load(f, v):
    return xr.open_dataset(f)[v].values.astype("f4")


def spec(a):
    """radially averaged power spectrum, mean over days"""
    a = np.nan_to_num(a - np.nanmean(a, (-2, -1), keepdims=True))
    p = (np.abs(np.fft.fft2(a)) ** 2).mean(0)
    k = np.fft.fftfreq(a.shape[-1]) * a.shape[-1]
    kr = np.hypot(*np.meshgrid(k, k)).astype(int).ravel()
    return (np.bincount(kr, p.ravel()) / np.bincount(kr))[1:]


def ranks(ens, t, rng):
    """rank of truth among members, ties broken at random (dry days)"""
    lt, eq = (ens < t).sum(0), (ens == t).sum(0)
    return lt + np.floor(rng.random(lt.shape) * (eq + 1)).astype(int)


def main():
    O.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    fs, fb, fq, fr = (plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True),
                      plt.subplots(3, 4, figsize=(17, 12), constrained_layout=True),
                      plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True),
                      plt.subplots(3, 2, figsize=(12, 11), constrained_layout=True))
    for i, dom in enumerate(GCM):
        tru = xr.open_dataset(D / f"raw/cordex-ml-bench/{dom}_domain/test/historical/target/pr_tasmax_{GCM[dom]}_1981-2000.nc")
        _, tru = align(xr.open_dataset(path("resflow_xfit", dom)), tru)  # SA target has leap days, predictions do not
        date = tru.time.values
        T = {v: tru[v].values.astype("f4") for v in V}
        if tru["pr"].attrs.get("units", "").startswith("kg"):  # SA: kg m-2 s-1 -> mm/day, as in evaluate.py
            T["pr"] *= 86400.0
        Dt = {v: load(path("detmean", dom), v) for v in V}
        E = {v: load(path("resflow_xfit", dom), v) for v in V}
        B = {v: load(path("resflow", dom), v) for v in V} if path("resflow", dom).exists() else None
        day = int(np.argsort(np.nanmean(T["pr"], (1, 2)))[-30])  # a heavy-rain day, not the most extreme one

        # 1. sample day
        fig, ax = plt.subplots(2, 5, figsize=(17, 6.6), constrained_layout=True)
        for r, (v, cm, lab) in enumerate([("pr", "Blues", "mm/day"), ("tasmax", "RdYlBu_r", "K")]):
            lo, hi = (0, np.nanpercentile(T[v][day], 99.5)) if v == "pr" else np.nanpercentile(T[v][day], [1, 99])
            for c, (f, name) in enumerate([(T[v][day], "truth (RCM)"), (Dt[v][day], "mean U-Net")]
                                          + [(E[v][m, day], f"flow member {m + 1}") for m in range(3)]):
                im = ax[r, c].imshow(f, origin="lower", cmap=cm, vmin=lo, vmax=hi)
                ax[r, c].set(xticks=[], yticks=[], title=f"{v}: {name}")
            fig.colorbar(im, ax=ax[r], shrink=0.85, label=lab)
        fig.suptitle(f"{dom} test day {str(date[day])[:10]} (perfect predictors, {GCM[dom]}), cross-fitted flow")
        fig.savefig(O / f"1_sample_day_{dom}.png", dpi=110)
        plt.close(fig)

        idx = np.sort(rng.choice(len(date), 365, replace=False))
        for j, v in enumerate(V):
            # 2. spectra
            a = fs[1][i, j]
            runs = [(T[v], "truth", "k-"), (Dt[v], "mean U-Net", "C1--")] + ([(B[v][0], "flow member", "C3:")] if B else []) \
                + [(E[v][0], "cross-fitted flow member", "C0-")]
            for f, name, st in runs:
                s = spec(f[idx])
                a.loglog(np.arange(1, len(s) + 1), s, st, label=name)
            a.set(title=f"{dom} {v} power spectrum (365 test days)", xlabel="wavenumber")
            a.legend(fontsize=8)

            # 3. mean bias maps
            b = 3 if v == "pr" else 1
            em = E[v].mean(0)
            for c, (f, name) in enumerate([(Dt[v], "mean U-Net"), (em, "cross-fitted flow, ens. mean")]):
                a = fb[1][i, 2 * j + c]
                im = a.imshow(np.nanmean(f, 0) - np.nanmean(T[v], 0), origin="lower", cmap="BrBG" if v == "pr" else "RdBu_r", vmin=-b, vmax=b)
                a.set(xticks=[], yticks=[], title=f"{dom} {v} mean bias: {name}")
            fb[0].colorbar(im, ax=fb[1][i, 2 * j:2 * j + 2], shrink=0.8, label="mm/day" if v == "pr" else "K")

            # 4. upper quantiles
            q = np.linspace(0.5, 0.9999, 300)
            a = fq[1][i, j]
            for f, name, st in [(T[v], "truth", "k-"), (Dt[v], "mean U-Net", "C1--"), (E[v][0], "cross-fitted flow member", "C0-")]:
                a.plot(1 / (1 - q), np.nanquantile(f[::4, ::4, ::4], q), st, label=name)
            a.set(xscale="log", xlabel="return level 1/(1-q), pixel-days", ylabel=v, title=f"{dom} {v} upper quantiles")
            a.legend(fontsize=8)

            # 5. rank histograms (calibration)
            a = fr[1][i, j]
            pix = rng.choice(T[v][0].size, 3000, replace=False)
            t = T[v].reshape(len(date), -1)[:, pix]
            ok = np.isfinite(t)
            for ens, name, st in ([(B[v], "flow", "C3")] if B else []) + [(E[v], "cross-fitted flow", "C0")]:
                r = ranks(ens.reshape(ens.shape[0], len(date), -1)[:, :, pix], t, rng)[ok]
                h = np.bincount(r, minlength=ens.shape[0] + 1) / r.size
                a.step(np.arange(len(h)), h, st, where="mid", label=name)
            a.axhline(1 / (E[v].shape[0] + 1), color="k", lw=0.8, ls="--", label="ideal")
            a.set(title=f"{dom} {v} rank histogram (3000 pixels x all days)", xlabel="rank of truth among 10 members", ylim=(0, None))
            a.legend(fontsize=8)
        del T, Dt, E, B
    for (fig, _), name in zip((fs, fb, fq, fr), ("2_spectra", "3_bias", "4_extremes", "5_rank_hist")):
        fig.savefig(O / f"{name}.png", dpi=100)
        plt.close(fig)

    # 6. training curves
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for (dom, run), st in zip([(d, r) for d in GCM for r in ("flow", "flow_xfit")], ["C3", "C0", "x", "C2", "y", "C1"]):
        f = D / f"runs/{dom}/ESD_pseudo_reality/{run}/log.jsonl"
        if not f.exists():
            continue
        r = [json.loads(line) for line in open(f)]
        val = [d for d in r if "val/crps_norm" in d]
        ax[0].plot([d["step"] for d in val], [d["val/crps_norm"] for d in val], st, marker=".", label=f"{dom} {run}")
        ax[1].plot([d["step"] for d in val], [d["val/loss"] for d in val], st, marker=".", label=f"{dom} {run}")
    ax[0].set(title="flow val CRPS (normalised units, 32 days x 8 members)", xlabel="step")
    ax[1].set(title="flow val flow-matching loss", xlabel="step", ylim=(0, 0.8))
    for a in ax:
        a.legend(fontsize=8)
    fig.savefig(O / "6_training.png", dpi=110)
    plt.close(fig)

    # 7. scorecard against the paper
    fig, ax = plt.subplots(3, 1, figsize=(13, 10.5), constrained_layout=True)
    for a, dom in zip(ax, GCM):
        rows = {}
        for sub, name in [("detmean", "ours: mean U-Net"), ("resflow", "ours: flow"), ("resflow_xfit", "ours: cross-fitted flow")]:
            f = Path(str(path(sub, dom)) + ".metrics.json")
            if f.exists():
                m = json.loads(f.read_text())
                rows[name] = [m[k] for k in KEYS]
        rows.update(REF[dom])
        mat = np.array(list(rows.values()))
        a.imshow(np.log(mat / mat.min(0)), cmap="RdYlGn_r", vmin=0, vmax=2, aspect="auto")
        for r, row in enumerate(mat):
            for c, x in enumerate(row):
                a.text(c, r, f"{x:.3g}", ha="center", va="center", fontsize=9)
        a.set_xticks(range(len(KEYS)), [k.replace("_bias", "").replace("_", " ") for k in KEYS])
        a.set_yticks(range(len(rows)), list(rows))
        a.set_title(f"{dom}: test 1981-2000 perfect, lower is better (colour = log ratio to best in column)")
    fig.savefig(O / "7_scorecard.png", dpi=110)
    plt.close(fig)
    print("wrote", sorted(p.name for p in O.glob("*.png")))


if __name__ == "__main__":
    main()

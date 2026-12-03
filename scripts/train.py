"""Train the mean U-Net (--stage mean) or the flow-matching residual model (--stage flow) for one domain/experiment.

    python scripts/train.py --domain NZ --experiment ESD_pseudo_reality --stage mean
    python scripts/train.py --domain NZ --experiment ESD_pseudo_reality --stage flow   # needs the mean run's best.pt

Writes <out>/last.pt (resumable: rerun the same command), <out>/best.pt (EMA weights for flow) and <out>/log.jsonl.
Default <out> = data/runs/<domain>/<experiment>/<stage>.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from downscaling import data as D
from downscaling.flow import crps, fm_loss, masked_mse, sample
from downscaling.unet import make_net

DEFAULTS = {"mean": dict(steps=20_000, lr=2e-4, base=32), "flow": dict(steps=40_000, lr=1e-4, base=64)}  # val loss is best by step 4-14k (mean) / ~18k (flow); both overfit after


def parse_years(s):
    """'1979-1980,2098-2099' -> [1979, 1980, 2098, 2099]"""
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", required=True, choices=sorted(D.TRAIN_GCM))
    p.add_argument("--experiment", required=True, choices=sorted(D.TRAIN_PERIOD))
    p.add_argument("--stage", required=True, choices=["mean", "flow"])
    p.add_argument("--val-years", help="held out for model selection, e.g. 1979-1980,2098-2099 (default: last 2 years of each block)")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float)
    p.add_argument("--base", type=int, help="U-Net width (mean 32, flow 64)")
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--mean-ckpt", help="flow stage: mean checkpoint (default <out>/../mean/best.pt)")
    p.add_argument("--fold", type=int, help="mean stage: also hold out the training years with year %% folds == fold; "
                   "the flow stage then uses these out-of-fold means for its residuals (cross-fitting)")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--out")
    p.add_argument("--hours", type=float, default=1e9, help="save and stop after this many hours (SLURM limit)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for k, v in DEFAULTS[args.stage].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    val_years = parse_years(args.val_years) if args.val_years else D.default_val_years(args.experiment)
    args.val_years = ",".join(map(str, val_years))
    sub = args.stage if args.fold is None else f"mean_fold{args.fold}"
    out = Path(args.out or D.RUNS / args.domain / args.experiment / sub)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    stage = args.stage

    def ac():
        return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    d = D.load_training(args.domain, args.experiment, val_years)
    st = d["stats"]
    x = D.norm_x(torch.from_numpy(d["x"]), st)
    y = D.norm_y(torch.from_numpy(d["y"]), st)
    condr = D.Conditioner(d["grid"], D.norm_orog(torch.from_numpy(d["orog"]), st)).to(dev)
    tr = torch.from_numpy(~d["val"]).nonzero().squeeze(1)
    va = torch.from_numpy(d["val"]).nonzero().squeeze(1)
    years = torch.tensor([int(s[:4]) for s in d["dates"]])
    if args.fold is not None:
        tr = tr[years[tr] % args.folds != args.fold]
        assert len(tr), "the fold holds out every training year"
    n_x, hw, n_y = x.shape[1], x.shape[2] * x.shape[3], y.shape[1]
    print(f"{args.domain}/{args.experiment}/{stage}: train {len(tr)} days, val {len(va)} days ({args.val_years}), "
          f"x {tuple(x.shape)}, y {tuple(y.shape)}, {dev}", flush=True)

    net = make_net(stage, n_x, hw, args.base, n_y).to(dev)
    print(f"params {sum(q.numel() for q in net.parameters()) / 1e6:.1f}M", flush=True)
    MU = None  # flow stage: mean prediction for every day, precomputed once
    if stage == "flow":
        def load_mean(path):
            ck = torch.load(path, map_location=dev, weights_only=False)
            m = make_net("mean", n_x, hw, ck["args"]["base"], n_y).to(dev)
            m.load_state_dict(ck["net"])
            return m.eval().requires_grad_(False), ck["args"]

        @torch.no_grad()
        def fill(m, idx):
            for i in range(0, len(idx), 256):
                cond, ctx = condr(x[idx[i:i + 256]].to(dev))
                with ac():
                    MU[idx[i:i + 256].to(dev)] = m(cond, ctx).float()

        MU = torch.empty(len(x), n_y, *y.shape[-2:], device=dev)
        fill(load_mean(args.mean_ckpt or out.parent / "mean/best.pt")[0], torch.arange(len(x)))
        folds = sorted(out.parent.glob("mean_fold*/best.pt"))
        for f in folds:  # cross-fitting: a training day gets the mean of the net that did not see its year
            m, a = load_mean(f)
            fill(m, tr[years[tr] % a["folds"] == a["fold"]])
            del m
        print(f"mean nets: full + {len(folds)} out-of-fold", flush=True)

    def batch(idx):
        xb, yb = x[idx].to(dev, non_blocking=True), y[idx].to(dev, non_blocking=True)
        cond, ctx = condr(xb)
        mask = torch.isfinite(yb).float()
        yb = torch.nan_to_num(yb)
        return cond, ctx, yb, mask, None if MU is None else MU[idx.to(dev)]

    res_std = None
    if stage == "flow":  # scale of the residual the flow model has to generate (deterministic given the mean net)
        with torch.no_grad():
            s, n = torch.zeros(n_y, device=dev), torch.zeros(n_y, device=dev)
            for i in range(0, len(tr), 256):
                cond, ctx, yb, mask, mu = batch(tr[i:i + 256])
                s += (((yb - mu) * mask) ** 2).sum((0, 2, 3))
                n += mask.sum((0, 2, 3))
            res_std = (s / n).sqrt().view(1, -1, 1, 1)
        print(f"residual std (normalised units): {res_std.flatten().tolist()}", flush=True)

    def loss_fn(idx):
        cond, ctx, yb, mask, mu = batch(idx)
        if stage == "mean":
            return masked_mse(net(cond, ctx).float(), yb, mask)
        r = torch.nan_to_num((yb - mu) / res_std) * mask
        return fm_loss(net, r, torch.cat([cond, mu], 1), ctx, mask)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    warm = max(1, min(1000, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True) if stage == "flow" else None

    @torch.no_grad()
    def evaluate():
        net.eval()
        enet = ema.module if ema else net
        enet.eval()
        tot, n = 0.0, 0
        se, cnt = torch.zeros(n_y, device=dev), torch.zeros(n_y, device=dev)
        for i in range(0, len(va), 128):
            idx = va[i:i + 128]
            cond, ctx, yb, mask, mu = batch(idx)
            with ac():
                if stage == "mean":
                    pred = net(cond, ctx).float()
                    tot += masked_mse(pred, yb, mask).item() * len(idx)
                    err = (D.denorm_y(pred, st) - D.denorm_y(yb, st)) * mask
                    se += (err ** 2).sum((0, 2, 3))
                    cnt += mask.sum((0, 2, 3))
                else:
                    r = torch.nan_to_num((yb - mu) / res_std) * mask
                    tot += fm_loss(net, r, torch.cat([cond, mu], 1), ctx, mask).item() * len(idx)
            n += len(idx)
        m = {"val/loss": tot / n}
        if stage == "mean":
            rm = (se / cnt).sqrt().tolist()
            m.update({f"val/rmse_{v}": r for v, r in zip(st["y_names"], rm)})
            key = m["val/loss"]
        else:  # small fixed ensemble on the first 32 val days with the EMA weights
            cond, ctx, yb, mask, mu = batch(va[:32])
            with ac():
                samples = torch.stack([mu + res_std * sample(enet, torch.cat([cond, mu], 1), ctx, steps=16, out_ch=n_y) for _ in range(8)])
            phys = torch.stack([D.denorm_y(s_, st) for s_ in samples])
            yp = D.denorm_y(yb, st)
            m["val/crps_norm"] = crps(samples, yb, mask).item()
            for k, v in enumerate(st["y_names"]):
                m[f"val/crps_{v}"] = crps(phys[:, :, k], yp[:, k], mask[:, k]).item()
            key = m["val/crps_norm"]
        net.train()
        return m, key

    step, best_key = 0, math.inf

    def save(path, best=False):
        ck = {"net": (ema.module if (ema and best) else net).state_dict(), "step": step, "args": vars(args), "stats": st, "hw": hw,
              "grid": condr.grid[0].cpu(), "orog": condr.orog[0, 0].cpu(),
              "res_std": None if res_std is None else res_std.cpu(), "metric": best_key}
        if not best:
            ck.update(opt=opt.state_dict(), sched=sched.state_dict(), ema=None if ema is None else ema.state_dict())
        torch.save(ck, path)

    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema:
            ema.load_state_dict(ck["ema"])
        step, best_key = ck["step"], ck["metric"]
        print(f"resumed from step {step}", flush=True)

    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    run_loss, n_loss = 0.0, 0
    net.train()
    while step < args.steps:
        idx = tr[torch.randint(len(tr), (args.batch,))]
        with ac():
            loss = loss_fn(idx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema:
            ema.update_parameters(net)
        step += 1
        run_loss += loss.item()
        n_loss += 1
        if step % 100 == 0:
            rec = {"step": step, "loss": run_loss / n_loss, "lr": sched.get_last_lr()[0], "min": (time.time() - t0) / 60}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            run_loss, n_loss = 0.0, 0
        if step % args.eval_every == 0 or step == args.steps:
            m, key = evaluate()
            m["step"] = step
            print(json.dumps(m), flush=True)
            log.write(json.dumps(m) + "\n")
            log.flush()
            if key < best_key:
                best_key = key
                save(out / "best.pt", best=True)
            save(out / "last.pt")
        if time.time() - t0 > args.hours * 3600:
            save(out / "last.pt")
            print(f"time limit: stopped at step {step}", flush=True)
            break
    print(f"done: step {step}, best {best_key:.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

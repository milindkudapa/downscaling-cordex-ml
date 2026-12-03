"""One conv U-Net for both stages. A conditioning vector (global context, plus the flow time t when given)
is added inside every residual block, DDPM-style."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    return nn.GroupNorm(math.gcd(32, c), c)


def time_embedding(t, dim):
    """t in [0,1] -> sinusoidal features [B,dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * 1000.0 * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(emb, cout)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x))) + self.e(emb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch, out_ch, ctx_dim, base=64, mults=(1, 2, 4, 8), n_res=2, emb_dim=256):
        super().__init__()
        self.emb_dim = emb_dim
        self.t_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.ctx_mlp = nn.Sequential(nn.Linear(ctx_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)
        chs, c = [base], base
        self.enc = nn.ModuleList()
        for i, m in enumerate(mults):
            for _ in range(n_res):
                self.enc.append(ResBlock(c, base * m, emb_dim))
                c = base * m
                chs.append(c)
            if i < len(mults) - 1:
                self.enc.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                chs.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim), ResBlock(c, c, emb_dim)])
        self.dec = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(n_res + 1):
                self.dec.append(ResBlock(c + chs.pop(), base * m, emb_dim))
                c = base * m
            if i > 0:
                self.dec.append(nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c, c, 3, padding=1)))
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))

    def forward(self, x, ctx, t=None):
        emb = self.ctx_mlp(ctx)
        if t is not None:
            emb = emb + self.t_mlp(time_embedding(t, self.emb_dim))
        h = self.inp(x)
        hs = [h]
        for m in self.enc:
            h = m(h, emb) if isinstance(m, ResBlock) else m(h)
            hs.append(h)
        for m in self.mid:
            h = m(h, emb)
        for m in self.dec:
            h = m(torch.cat([h, hs.pop()], 1), emb) if isinstance(m, ResBlock) else m(h)
        return self.out(h)


def make_net(stage, n_x, hw, base, n_y=2):
    """stage 'mean': (predictors + orog) -> n_y targets. stage 'flow': (r_t, predictors + orog, mu) -> velocity."""
    in_ch = n_x + 1 if stage == "mean" else n_x + 1 + 2 * n_y
    return UNet(in_ch, n_y, ctx_dim=n_x * hw, base=base)

"""Flow matching for the residual r = (y_norm - mu(x)) / res_std, and the ensemble metrics used for validation."""
from __future__ import annotations

import torch


def masked_mse(pred, target, mask):
    return ((pred - target) ** 2 * mask).sum() / mask.sum().clamp_min(1)


def fm_loss(net, r, cond, ctx, mask):
    """Straight path r_t = (1-t) z + t r; regress the velocity r - z (Lipman et al. 2023)."""
    t = torch.rand(r.shape[0], device=r.device)
    z = torch.randn_like(r)
    tb = t.view(-1, 1, 1, 1)
    v = net(torch.cat([(1 - tb) * z + tb * r, cond], 1), ctx, t)
    return masked_mse(v, r - z, mask)


@torch.no_grad()
def sample(net, cond, ctx, steps=32, out_ch=2, generator=None):
    """Integrate dr/dt = v(r, t) from t=0 (noise) to t=1 (residual) with Heun's method."""
    B, _, H, W = cond.shape
    r = torch.randn(B, out_ch, H, W, device=cond.device, generator=generator)
    ts = torch.linspace(0, 1, steps + 1, device=cond.device)
    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        v0 = net(torch.cat([r, cond], 1), ctx, t0.expand(B)).float()
        r1 = r + (t1 - t0) * v0
        if i == steps - 1:
            return r1
        v1 = net(torch.cat([r1, cond], 1), ctx, t1.expand(B)).float()
        r = r + (t1 - t0) * 0.5 * (v0 + v1)
    return r


def crps(samples, y, mask=None):
    """Fair ensemble CRPS (Ferro 2014): E|X-y| - sum_{i!=j}|X_i-X_j| / (2 M (M-1)).
    samples [M,...], y [...] -> per-element CRPS [...], or its masked mean when mask is given."""
    M = samples.shape[0]
    e1 = (samples - y).abs().mean(0)
    e2 = (samples[:, None] - samples[None]).abs().sum((0, 1)) / (M * (M - 1))
    c = e1 - 0.5 * e2
    if mask is None:
        return c
    return (c * mask).sum() / mask.sum().clamp_min(1)

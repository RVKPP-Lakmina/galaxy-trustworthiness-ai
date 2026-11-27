"""SmoothGrad (manual, captum-free): mean |d logit / d x| over noisy copies, noise = frac * input range."""
from __future__ import annotations

import torch


def _norm01(m):
    flat = m.flatten(1)
    mn, mx = flat.min(1)[0][:, None, None], flat.max(1)[0][:, None, None]
    return (m - mn) / (mx - mn + 1e-8)


def smoothgrad(model, x, target=None, n=25, noise=0.15, chunk=5, seed=0):
    """x (B,3,H,W) float 0-1 -> (map (B,H,W) in [0,1] on x.device, target (B,) long tensor).
    Per-pixel attribution = channel-summed mean absolute gradient across n noisy samples."""
    was_training = model.training
    model.eval()
    g = torch.Generator(device=x.device).manual_seed(seed)
    if target is None:
        with torch.no_grad():
            target = model(x).argmax(1)
    elif isinstance(target, int):
        target = torch.full((x.shape[0],), target, device=x.device, dtype=torch.long)
    B = x.shape[0]
    rng = (x.flatten(1).max(1)[0] - x.flatten(1).min(1)[0]).view(B, 1, 1, 1)
    acc = torch.zeros(B, *x.shape[-2:], device=x.device)
    done = 0
    while done < n:
        k = min(chunk, n - done)
        xs = x.unsqueeze(0).expand(k, *x.shape)
        eps = torch.randn(xs.shape, generator=g, device=x.device, dtype=x.dtype)
        xn = (xs + noise * rng * eps).reshape(k * B, *x.shape[1:]).detach().requires_grad_(True)
        with torch.enable_grad():
            out = model(xn)
            sel = out.gather(1, target.repeat(k).view(-1, 1)).sum()
            grad, = torch.autograd.grad(sel, xn)
        acc += grad.abs().sum(1).view(k, B, *x.shape[-2:]).sum(0)
        done += k
    model.train(was_training)
    return _norm01(acc / n), target

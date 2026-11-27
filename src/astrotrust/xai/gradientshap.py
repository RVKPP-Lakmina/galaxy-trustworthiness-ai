"""GradientSHAP via captum with an in-distribution background (val images at severity 0)."""
from __future__ import annotations

import torch

from .smoothgrad import _norm01


def gradientshap(model, x, background, target=None, n_samples=20, sub_batch=2, seed=0):
    """x (B,3,H,W); background (K,3,H,W) on same device. Returns (map (B,H,W) in [0,1], target)."""
    from captum.attr import GradientShap
    was_training = model.training
    model.eval()
    if target is None:
        with torch.no_grad():
            target = model(x).argmax(1)
    elif isinstance(target, int):
        target = torch.full((x.shape[0],), target, device=x.device, dtype=torch.long)
    torch.manual_seed(seed)
    gs = GradientShap(model)
    outs = []
    for i in range(0, x.shape[0], sub_batch):
        xb = x[i:i + sub_batch].clone().requires_grad_(True)
        with torch.enable_grad():
            a = gs.attribute(xb, baselines=background, n_samples=n_samples, stdevs=0.0, target=target[i:i + sub_batch])
        outs.append(a.detach().abs().sum(1))
    model.train(was_training)
    return _norm01(torch.cat(outs)), target

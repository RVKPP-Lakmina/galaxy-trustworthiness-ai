"""Faithfulness metrics: deletion/insertion AUC (sky-noise fill), ROAD, cascading randomisation, OGSF, baselines.

Conventions: saliency maps are (B,H,W) tensors, non-negative, min-max normalised. Probabilities are the softmax
of the explained class. Lower is better for del_auc and road (MoRF removal); higher is better for ins_auc, ogsf.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

BORDER = 8


# ---------------------------------------------------------------- helpers
def sky_stats(x, border=BORDER):
    """Per-image, per-channel mean/std of the image border strip (sky). x (B,3,H,W)."""
    m = torch.ones(x.shape[-2:], dtype=torch.bool, device=x.device)
    m[border:-border, border:-border] = False
    v = x[:, :, m]  # (B,3,P)
    return v.mean(-1)[..., None, None], v.std(-1)[..., None, None].clamp_min(1e-3)


def sky_noise(x, gen=None):
    mu, sd = sky_stats(x)
    n = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    return (mu + sd * n).clamp(0, 1)


def _rank(sal, gen=None):
    """Rank position (B,N) of each pixel, 0 = most salient; tiny jitter breaks ties (Grad-CAM plateaus)."""
    s = sal.flatten(1)
    jit = torch.rand(s.shape, generator=gen, device=s.device) * 1e-6
    order = (-(s + jit)).argsort(1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(s.shape[1], device=s.device).expand_as(order))
    return rank


@torch.no_grad()
def _prob(model, x, target, chunk=64):
    """x (M,3,H,W), target (M,) -> prob of target (M,)."""
    out = []
    for i in range(0, x.shape[0], chunk):
        out.append(torch.softmax(model(x[i:i + chunk]), 1).gather(1, target[i:i + chunk, None])[:, 0])
    return torch.cat(out)


# ---------------------------------------------------------------- deletion / insertion
@torch.no_grad()
def deletion_insertion(model, x, sal, target, steps=21, seed=0):
    """Returns (del_auc, ins_auc) as (B,) numpy. Pixels ranked by saliency are replaced by (deletion) /
    revealed from (insertion) a sky-noise-filled image. AUC over removed fraction in [0,1]."""
    model.eval()
    B, _, H, W = x.shape
    gen = torch.Generator(device=x.device).manual_seed(seed)
    noise = sky_noise(x, gen)
    rank = _rank(sal, gen).view(B, 1, H, W)
    fr = torch.linspace(0, 1, steps, device=x.device)
    k = torch.round(fr * H * W).long().view(-1, 1, 1, 1)
    dels, inss = [], []
    for b in range(B):
        top = rank[b:b + 1] < k  # (S,1,H,W): True = among the top-k salient pixels
        xd = torch.where(top, noise[b:b + 1], x[b:b + 1])
        xi = torch.where(top, x[b:b + 1], noise[b:b + 1])
        t = target[b:b + 1].expand(steps)
        dels.append(torch.trapezoid(_prob(model, xd, t), fr))
        inss.append(torch.trapezoid(_prob(model, xi, t), fr))
    return torch.stack(dels).cpu().numpy(), torch.stack(inss).cpu().numpy()


# ---------------------------------------------------------------- ROAD
_K = torch.tensor([[0.0732, 0.1768, 0.0732], [0.1768, 0.0, 0.1768], [0.0732, 0.1768, 0.0732]])


def impute(x, removed, iters=100, noise_scale=0.5, gen=None):
    """Noisy linear imputation (ROAD): removed pixels = weighted mean of neighbours (Jacobi iterations),
    plus sky-scaled noise. x (M,3,H,W); removed (M,1,H,W) bool."""
    known = (~removed).float()
    mean = (x * known).sum((2, 3), keepdim=True) / known.sum((2, 3), keepdim=True).clamp_min(1)
    v = torch.where(removed, mean.expand_as(x), x)
    k = (_K / _K.sum()).to(x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    for _ in range(iters):
        nb = F.conv2d(F.pad(v, (1, 1, 1, 1), mode="replicate"), k, groups=3)
        v = torch.where(removed, nb, x)
    _, sd = sky_stats(x)
    n = torch.randn(v.shape, generator=gen, device=x.device)
    return (v + removed * noise_scale * sd * n).clamp(0, 1)


@torch.no_grad()
def road(model, x, sal, target, percentiles=(0.1, 0.2, 0.3, 0.4, 0.5), seed=0):
    """Mean predicted-class probability after imputing the top-p most salient pixels, averaged over p
    (MoRF; lower = more faithful). Returns (B,) numpy."""
    model.eval()
    B, _, H, W = x.shape
    gen = torch.Generator(device=x.device).manual_seed(seed)
    rank = _rank(sal, gen).view(B, 1, H, W)
    ps = torch.tensor(list(percentiles), device=x.device).view(-1, 1, 1, 1)
    res = []
    for b in range(B):
        rem = rank[b:b + 1] < torch.round(ps * H * W).long()
        xi = impute(x[b:b + 1].expand(len(ps), -1, -1, -1), rem, gen=gen)
        res.append(_prob(model, xi, target[b:b + 1].expand(len(ps))).mean())
    return torch.stack(res).cpu().numpy()


# ---------------------------------------------------------------- OGSF
def galaxy_mask(img, disk_frac=0.2):
    """On-galaxy mask (H,W) bool. img: (3,H,W) float 0-1. photutils segmentation of the smoothed grayscale,
    keeping the source at (or nearest to) the centre; falls back to a central disk."""
    a = img.detach().cpu().numpy() if torch.is_tensor(img) else np.asarray(img)
    gray = a.mean(0)
    H, W = gray.shape
    yy, xx = np.mgrid[:H, :W]
    d2 = (yy - H / 2) ** 2 + (xx - W / 2) ** 2
    disk = d2 <= (disk_frac * H) ** 2
    try:
        from astropy.stats import sigma_clipped_stats
        from photutils.segmentation import detect_sources
        from scipy.ndimage import gaussian_filter
        sm = gaussian_filter(gray, 2.0)
        _, med, std = sigma_clipped_stats(sm, sigma=3.0)
        thr = med + 2.0 * max(std, 1e-4)
        try:
            seg = detect_sources(sm, thr, n_pixels=25)
        except TypeError:  # photutils < 3
            seg = detect_sources(sm, thr, npixels=25)
        if seg is None:
            return disk
        lab = np.asarray(seg.data)
        l = lab[H // 2, W // 2]
        if l == 0:  # nearest labelled pixel to the centre, within 15% of the image size
            d = np.where(lab > 0, d2, np.inf)
            j = np.argmin(d)
            if d.flat[j] > (0.15 * H) ** 2:
                return disk
            l = lab.flat[j]
        m = lab == l
        return m if m.sum() >= 25 else disk
    except Exception:
        return disk


def ogsf(sal, mask):
    """Fraction of saliency mass inside the on-galaxy mask. sal (H,W) >=0; mask (H,W) bool. In [0,1]."""
    s = sal.detach().cpu().numpy() if torch.is_tensor(sal) else np.asarray(sal)
    s = np.clip(s.astype(np.float64), 0, None)
    tot = s.sum()
    if tot <= 0:
        return float(mask.mean())
    return float(np.clip(s[mask].sum() / tot, 0.0, 1.0))


# ---------------------------------------------------------------- baselines
def random_map(B, H, W, device="cpu", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(B, H, W, generator=g, device=device)


def centre_gauss_map(B, H, W, device="cpu", sigma_frac=0.15):
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    s = sigma_frac * H
    m = torch.exp(-((yy - (H - 1) / 2) ** 2 + (xx - (W - 1) / 2) ** 2) / (2 * s * s)).float()
    return m.expand(B, H, W).contiguous()


# ---------------------------------------------------------------- cascading parameter randomisation
def _randomise(module, gen):
    for p in module.parameters(recurse=False):
        with torch.no_grad():
            if p.dim() > 1:
                std = (2.0 / max(1, p[0].numel())) ** 0.5
                p.copy_(torch.randn(p.shape, generator=gen, device=p.device) * std)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, device=p.device) * 0.1)


def cascading_sanity(model, x, target, map_fn, base_map, stages=5, seed=0):
    """Randomise layers top (head) to bottom in `stages` cumulative steps on a deep copy; recompute the map with
    map_fn(model_copy, x, target)->(B,H,W) and return mean Spearman(original, randomised) over stages, (B,) numpy.
    Low values = the method depends on learned weights (passes the sanity check)."""
    from scipy.stats import spearmanr
    m = copy.deepcopy(model).eval()
    gen = torch.Generator(device=x.device).manual_seed(seed)
    mods = [mm for mm in m.modules() if any(True for _ in mm.parameters(recurse=False))][::-1]
    base = base_map.flatten(1).cpu().numpy()
    sims = []
    for ch in np.array_split(np.arange(len(mods)), stages):
        for i in ch:
            _randomise(mods[i], gen)
        mp = map_fn(m, x, target).flatten(1).cpu().numpy()
        sims.append([spearmanr(base[b], mp[b])[0] if mp[b].std() > 0 and base[b].std() > 0 else np.nan
                     for b in range(len(base))])
    del m
    return np.nanmean(np.array(sims, dtype=float), axis=0)

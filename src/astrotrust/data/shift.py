"""Synthetic DECaLS -> SDSS-like domain shift. Severity 0..4; 0 is identity."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

_FWHM2SIG = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def shift_params(severity, cfg, img_px=224, fov_px=256):
    """Return (blur_sigma_px, downsample_factor, noise_sigma) for a severity."""
    t = float(severity) / max(cfg["severities"]) if severity else 0.0
    f_in, f_out = cfg["fwhm_in_arcsec"], cfg["fwhm_out_arcsec"]
    fwhm = f_in + (f_out - f_in) * t
    added = math.sqrt(max(fwhm ** 2 - f_in ** 2, 0.0))   # arcsec, added in quadrature
    px = cfg["pxscale_in"] * fov_px / img_px             # arcsec per working pixel
    sigma = added * _FWHM2SIG / px
    ratio = cfg["pxscale_in"] / cfg["pxscale_out"]
    factor = 1.0 + (ratio - 1.0) * t                     # 1 -> 0.662
    noise = cfg["noise_sigma_max"] * t
    return sigma, factor, noise


def _gauss_blur(x, sigma):
    if sigma <= 1e-6:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    xp = F.pad(x, (r, r, r, r), mode="reflect")
    xp = F.conv2d(xp, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(xp, k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


def apply_shift(x, severity, cfg, generator=None):
    """x: (B,C,H,W) uint8 or float in [0,1]. Returns float32 in [0,1], same shape."""
    x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
    if not severity:
        return x
    H, W = x.shape[-2:]
    sigma, factor, noise = shift_params(severity, cfg, img_px=H)
    y = _gauss_blur(x, sigma)
    if factor < 1.0:
        h, w = max(8, round(H * factor)), max(8, round(W * factor))
        y = F.interpolate(y, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
        y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
    if noise > 0:
        gdev = generator.device if generator is not None else y.device
        n = torch.randn(y.shape, generator=generator, device=gdev, dtype=y.dtype).to(y.device)
        y = y + noise * n
    return y.clamp(0, 1)

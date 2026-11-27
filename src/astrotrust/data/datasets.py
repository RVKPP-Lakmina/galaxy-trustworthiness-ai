"""Tensor dataset over the 224 memmap + GPU augmentation."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from .manifest import load_cfg, load_manifest, load_images
from .shift import apply_shift


class GalaxyDataset(Dataset):
    """Returns (x float32 CHW in [0,1], y, idx). Optional per-item shift (CPU)."""

    def __init__(self, split=None, cfg=None, work=None, shift_severity=0, shift_cfg=None,
                 seed=0, images=None, manifest=None):
        cfg = cfg or load_cfg()
        self.df = manifest if manifest is not None else load_manifest(cfg, work)
        self.X = images if images is not None else load_images(cfg, work)
        self.rows = self.df.index.values if split is None else self.df.index[self.df.split == split].values
        self.sev, self.scfg, self.seed = shift_severity, shift_cfg, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        idx = int(self.df.idx.iloc[r])
        x = torch.from_numpy(np.array(self.X[idx])).permute(2, 0, 1)
        if self.sev:
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + idx)
            x = apply_shift(x[None], self.sev, self.scfg, g)[0]
        else:
            x = x.float() / 255.0
        return x, int(self.df.label.iloc[r]), idx


def gpu_augment(x, generator=None):
    """Batch NCHW float [0,1] on any device: random flips, rot90, random rotation."""
    B, dev = x.shape[0], x.device
    gd = generator.device if generator is not None else dev
    r = lambda *s: torch.rand(*s, generator=generator, device=gd).to(dev)
    x = torch.where((r(B) < 0.5)[:, None, None, None], x.flip(-1), x)
    x = torch.where((r(B) < 0.5)[:, None, None, None], x.flip(-2), x)
    k = int(torch.randint(0, 4, (1,), generator=generator, device=gd))
    x = torch.rot90(x, k, (-2, -1))
    ang = (r(B) * 2 - 1) * math.pi
    c, s, z = torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)
    theta = torch.stack([torch.stack([c, -s, z], 1), torch.stack([s, c, z], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

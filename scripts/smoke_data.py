"""Smoke test for the data layer (run after `python -m astrotrust prepare`)."""
import torch
import yaml
from astrotrust.data.manifest import load_cfg, load_manifest, load_images
from astrotrust.data.shift import apply_shift, shift_params
from astrotrust.data.datasets import GalaxyDataset, gpu_augment

cfg = load_cfg()
scfg = yaml.safe_load(open("configs/shift.yaml"))
df, X = load_manifest(cfg), load_images(cfg)
assert X.shape == (len(df), 224, 224, 3) and X.dtype.name == "uint8"
assert set(df.split) == {"train", "val", "test"}
x = torch.from_numpy(X[:4].copy()).permute(0, 3, 1, 2).float() / 255
assert torch.equal(apply_shift(x, 0, scfg), x), "severity 0 must be identity"
g = torch.Generator().manual_seed(0)
prev = 0.0
for s in range(1, 5):
    y = apply_shift(x, s, scfg, g)
    assert y.shape == x.shape and 0 <= y.min() and y.max() <= 1
    d = (y - x).abs().mean().item()
    assert d > prev, "shift should grow with severity"
    prev = d
    print(s, [round(v, 3) for v in shift_params(s, scfg)], f"mean|d|={d:.4f}")
a = gpu_augment(x)
assert a.shape == x.shape
ds = GalaxyDataset("val", cfg, shift_severity=2, shift_cfg=scfg)
xi, yi, ii = ds[0]
assert xi.shape == (3, 224, 224) and xi.dtype == torch.float32
print("smoke_data OK; val size", len(ds))

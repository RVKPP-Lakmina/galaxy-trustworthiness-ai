import numpy as np
import torch

from astrotrust.xai import faithfulness as fa


class Toy(torch.nn.Module):
    """Class-1 logit = brightness of the central 40x40 patch; class 0 is constant."""

    def forward(self, x):
        c = x[:, :, 92:132, 92:132].mean((1, 2, 3))
        return torch.stack([torch.zeros_like(c), 12 * (c - 0.3)], 1)


def blob_batch(B=3, H=224):
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
    blob = torch.exp(-(((yy - H / 2) ** 2 + (xx - H / 2) ** 2) / (2 * 20.0 ** 2))).float()
    return (0.1 + 0.02 * torch.randn(B, 3, H, H, generator=g) + 0.8 * blob).clamp(0, 1)


def test_ogsf_range_and_centre_vs_random():
    x = blob_batch()
    mask = fa.galaxy_mask(x[0])
    assert mask.shape == (224, 224) and mask[112, 112]
    cg = fa.ogsf(fa.centre_gauss_map(1, 224, 224)[0], mask)
    rs = [fa.ogsf(fa.random_map(1, 224, 224, seed=s)[0], mask) for s in range(5)]
    assert 0 <= cg <= 1 and all(0 <= r <= 1 for r in rs)
    assert cg > max(rs)


def test_deletion_random_near_baseline_and_centre_better():
    x = blob_batch()
    model = Toy().eval()
    tgt = torch.ones(3, dtype=torch.long)
    p0 = torch.softmax(model(x), 1)[:, 1]
    d_c, i_c = fa.deletion_insertion(model, x, fa.centre_gauss_map(3, 224, 224), tgt)
    d_r, i_r = fa.deletion_insertion(model, x, fa.random_map(3, 224, 224), tgt)
    assert (d_c < d_r).all() and (i_c > i_r).all()
    # random-map deletion is the baseline: stable across random draws and bounded by the unperturbed prob
    d_r2, _ = fa.deletion_insertion(model, x, fa.random_map(3, 224, 224, seed=7), tgt)
    assert np.all(np.abs(d_r - d_r2) < 0.05) and np.all(d_r < p0.numpy())


def test_road_runs_and_range():
    x = blob_batch(2)
    r = fa.road(Toy().eval(), x, fa.centre_gauss_map(2, 224, 224), torch.ones(2, dtype=torch.long))
    assert r.shape == (2,) and np.all((r >= 0) & (r <= 1))

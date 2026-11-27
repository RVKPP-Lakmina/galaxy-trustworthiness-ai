"""Data-quality audit: blank/corrupt/duplicate-coordinate checks, class counts per split."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .manifest import load_cfg, load_manifest, load_images


def audit(cfg=None, work=None, out="results", dup_arcsec=1.0, chunk=1024):
    cfg = cfg or load_cfg()
    df = load_manifest(cfg, work)
    X = load_images(cfg, work)
    rows = []
    for i in range(0, len(df), chunk):
        x = np.asarray(X[i:i + chunk]).astype(np.float32).reshape(-1, X.shape[1] * X.shape[2] * 3)
        std, rng = x.std(1), x.max(1) - x.min(1)
        for j in range(len(x)):
            if not np.isfinite(x[j]).all():
                rows.append((i + j, "corrupt_nonfinite"))
            elif std[j] < 1.0 or rng[j] < 5:
                rows.append((i + j, "blank_low_variance"))
    from scipy.spatial import cKDTree
    ra, dec = np.deg2rad(df.ra.values), np.deg2rad(df.dec.values)
    v = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    thr = 2 * np.sin(np.deg2rad(dup_arcsec / 3600) / 2)
    seen = set()
    for a, b in sorted(cKDTree(v).query_pairs(thr)):
        if b not in seen:  # keep first occurrence, exclude later ones
            seen.add(b)
            rows.append((b, f"duplicate_coord_of_{a}"))
    ex = pd.DataFrame(rows, columns=["idx", "reason"])
    ex = ex.merge(df[["idx", "label", "split"]], on="idx", how="left")
    tdir = Path(out) / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    ex.to_csv(tdir / "data_quality.csv", index=False)
    counts = pd.crosstab(df.label, df.split)
    counts.to_csv(tdir / "class_counts_per_split.csv")
    print(f"[audit] N={len(df)} exclusions={len(ex)} -> {tdir / 'data_quality.csv'}")
    if len(ex):
        print(ex.reason.str.split("_of_").str[0].value_counts().to_string())
    print(counts.to_string())
    return ex, counts

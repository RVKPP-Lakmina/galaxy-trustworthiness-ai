"""Build work/images_224.npy (uint8 memmap) and work/manifest.csv from Galaxy10_DECals.h5."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def load_cfg(path="configs/data.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths(cfg: dict, data_root=None, work=None):
    root = Path(data_root or cfg["data_root"])
    w = Path(work or cfg["work_dir"])
    return root / cfg["h5"], w


def stratified_split(labels, fr, seed=42):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels))
    tr, rest = train_test_split(idx, test_size=fr["val"] + fr["test"], stratify=labels, random_state=seed)
    va, te = train_test_split(rest, test_size=fr["test"] / (fr["val"] + fr["test"]),
                              stratify=labels[rest], random_state=seed)
    split = np.empty(len(labels), dtype=object)
    split[tr], split[va], split[te] = "train", "val", "test"
    return split


def prepare(cfg=None, data_root=None, work=None, limit=None, chunk=256, force=False):
    import h5py
    import torch
    import torch.nn.functional as F
    cfg = cfg or load_cfg()
    h5p, w = paths(cfg, data_root, work)
    w.mkdir(parents=True, exist_ok=True)
    S = cfg["img_size"]
    npy, man = w / "images_224.npy", w / "manifest.csv"
    if npy.exists() and man.exists() and not force and limit is None:
        print(f"[prepare] {npy} exists; use --force to rebuild")
        return man
    with h5py.File(h5p, "r") as f:
        n = len(f["ans"]) if limit is None else min(limit, len(f["ans"]))
        ans = np.asarray(f["ans"][:n]).astype(np.int64)
        ra, dec = np.asarray(f["ra"][:n]), np.asarray(f["dec"][:n])
        out = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(n, S, S, 3))
        for i in range(0, n, chunk):
            x = torch.from_numpy(np.asarray(f["images"][i:min(i + chunk, n)])).permute(0, 3, 1, 2).float()
            x = F.interpolate(x, size=(S, S), mode="bilinear", antialias=True, align_corners=False)
            out[i:i + len(x)] = x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        out.flush()
        del out
    sp = cfg["split"]
    split = stratified_split(ans, sp, sp.get("seed", 42))
    df = pd.DataFrame({"idx": np.arange(n), "ra": ra, "dec": dec, "label": ans, "split": split,
                       "source": "decals"})
    df.to_csv(man, index=False)
    print(f"[prepare] wrote {npy} ({n},{S},{S},3) and {man}; splits: {df.split.value_counts().to_dict()}")
    return man


def load_manifest(cfg=None, work=None) -> pd.DataFrame:
    cfg = cfg or load_cfg()
    return pd.read_csv(Path(work or cfg["work_dir"]) / "manifest.csv")


def load_images(cfg=None, work=None, mode="r"):
    cfg = cfg or load_cfg()
    return np.load(Path(work or cfg["work_dir"]) / "images_224.npy", mmap_mode=mode)

"""Infer stage: logits + 30 head-only MC-dropout passes per ckpt x shift -> preds npz."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from astrotrust.models.factory import build_model

BS = 64  # fixed so per-batch shift seeds are reproducible


def add_parser(sub):
    p = sub.add_parser("infer", help="predictions under shift sev0..4 and real SDSS")
    p.add_argument("--backbone", nargs="+", default=None, help="default: all found in ckpt dir")
    p.add_argument("--seed", "--seeds", dest="seeds", type=int, nargs="+", default=None)
    p.add_argument("--shifts", nargs="+", default=["sev0", "sev1", "sev2", "sev3", "sev4", "real"])
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mc", type=int, default=30)
    p.add_argument("--data-root", default=None)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--shift-config", default="configs/shift.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=run)
    return p


def _shift(x, sev, cfg, seed):
    if sev == 0:
        return x
    from astrotrust.data.shift import apply_shift
    g = torch.Generator(device=x.device).manual_seed(seed)
    return apply_shift(x, sev, cfg, generator=g).clamp(0, 1)


def _extract(model, imgs, ids, sev, cfg, dev):
    """Backbone features once (shift seeded per (severity, first idx of batch))."""
    feats = []
    for i in range(0, len(ids), BS):
        b = ids[i:i + BS]
        x = torch.from_numpy(np.ascontiguousarray(imgs[b])).to(dev).permute(0, 3, 1, 2).float().div_(255)
        x = _shift(x, sev, cfg, 100003 * sev + int(b[0]))
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                f = model.features(x).float()
            if not torch.isfinite(f).all():  # fp16 kernels can emit NaN for some batch shapes (seen on T2000)
                f = model.features(x).float()  # recompute this batch in fp32
        feats.append(f)
    F = torch.cat(feats)
    model.eval()
    with torch.no_grad():
        L = model.head(F)
    return F, L


def run(args):
    work = Path(args.work_dir or os.path.join(args.data_root or ".", "work"))
    ckdir = Path(args.out) / "ckpt"
    pdir = Path(args.out) / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    shift_cfg = yaml.safe_load(open(args.shift_config))
    man = pd.read_csv(work / "manifest.csv")
    imgs = np.load(work / "images_224.npy", mmap_mode="r")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = []
    for p in sorted(ckdir.glob("*_s*.pt")):
        if p.name.endswith(".last.pt"):
            continue
        bb, s = p.stem.rsplit("_s", 1)
        if (args.backbone is None or bb in args.backbone) and (args.seeds is None or int(s) in args.seeds):
            jobs.append((p, bb, int(s)))
    real = None
    if "real" in args.shifts:
        rp = work / "sdss_xmatch.npz"
        if rp.exists():
            z = np.load(rp)
            real = {k: z[k] for k in ("images", "idx", "label")}
        else:
            print("[info] no sdss_xmatch.npz; skipping real")
    sel = man.index[man.split.isin(args.splits)].to_numpy()
    if args.limit:
        sel = np.sort(np.random.default_rng(0).permutation(sel)[:args.limit])
    ys, idxs, spls = man.label.to_numpy().astype(np.int64), man.idx.to_numpy(), man.split.to_numpy().astype(str)
    for p, bb, seed in jobs:
        todo = [s for s in args.shifts if args.force or not (pdir / f"{bb}_s{seed}_{s}.npz").exists()]
        if not todo:
            print(f"[skip] {p.name}")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = build_model(bb, ck["dropout"], pretrained=False)
        model.load_state_dict(ck["state"])
        model = model.to(dev).to(memory_format=torch.channels_last).eval()
        for shift in todo:
            if shift == "real":
                if real is None:
                    continue
                src, rows, sev = real["images"], np.arange(len(real["images"])), 0
                y, idx = real["label"].astype(np.int64), real["idx"]
                spl = man.split.reindex(idx).fillna("real").to_numpy().astype(str)  # DECaLS split of the matched galaxy
            else:
                src, rows, sev = imgs, sel, int(shift[3:])
                y, idx, spl = ys[sel], idxs[sel], spls[sel]
            F, L = _extract(model, src, rows, sev, shift_cfg, dev)
            model.head.train()  # dropout active, head only
            torch.manual_seed(seed)
            mc = torch.empty(args.mc, len(F), L.shape[1], dtype=torch.float16)
            with torch.no_grad():
                for m in range(args.mc):
                    mc[m] = torch.softmax(model.head(F), -1).half().cpu()
            model.head.eval()
            np.savez_compressed(pdir / f"{bb}_s{seed}_{shift}.npz", logits=L.cpu().numpy().astype(np.float32),
                                mc_probs=mc.numpy(), y=y, idx=np.asarray(idx), split=spl)
            acc = float((L.argmax(1).cpu().numpy() == y).mean())
            print(f"[saved] {bb}_s{seed}_{shift} n={len(F)} acc={acc:.4f}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

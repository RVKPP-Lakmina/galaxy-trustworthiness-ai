"""xai stage: attribution maps + faithfulness metrics per (backbone, seed, shift level, method) -> CSV."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from astrotrust.models.factory import build_model

from . import faithfulness as fa
from .explain import gradcam
from .gradientshap import gradientshap
from .smoothgrad import smoothgrad

BS = 4
COLS = ["idx", "shift", "method", "pred", "correct", "msp", "del_auc", "ins_auc", "road", "ogsf", "sanity_sim"]
BASELINES = ["random", "centre_gauss"]


def add_parser(sub, name="xai"):
    p = sub.add_parser(name, help="XAI maps + faithfulness metrics")
    p.add_argument("--backbone", nargs="+", default=["resnet34"])
    p.add_argument("--seed", "--seeds", dest="seeds", type=int, nargs="+", default=[0])
    p.add_argument("--shifts", nargs="+", default=["sev0", "sev1", "sev2", "sev3", "sev4"])
    p.add_argument("--methods", nargs="+", default=None, help="gradcam smoothgrad gradientshap random centre_gauss")
    p.add_argument("--limit", type=int, default=None, help="images per shift level (overrides config)")
    p.add_argument("--sanity-n", type=int, default=50, help="images per method/shift that get sanity_sim")
    p.add_argument("--target", choices=["pred", "true"], default="pred")
    p.add_argument("--xai-config", default="configs/xai.yaml")
    p.add_argument("--shift-config", default="configs/shift.yaml")
    p.add_argument("--data-root", default=None)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=run)
    return p


def _strat(pool, labels, n, rng):
    """Stratified (proportional per class) sample of n from pool, returned shuffled."""
    n = min(n, len(pool))
    cls, cnt = np.unique(labels[pool], return_counts=True)
    exact = n * cnt / cnt.sum()
    quota = np.floor(exact).astype(int)
    quota[np.argsort(-(exact - quota))[: n - quota.sum()]] += 1
    pick = [rng.permutation(pool[labels[pool] == c])[:q] for c, q in zip(cls, quota)]
    return rng.permutation(np.concatenate(pick))


def _shift(x, sev, cfg, seed):
    if sev == 0:
        return x
    from astrotrust.data.shift import apply_shift
    g = torch.Generator(device=x.device).manual_seed(seed)
    return apply_shift(x, sev, cfg, generator=g).clamp(0, 1)


def _map_fn(method, bg, xc):
    if method == "gradcam":
        return lambda m, x, t: torch.as_tensor(gradcam(m, x, t)[0], device=x.device)
    if method == "smoothgrad":
        return lambda m, x, t: smoothgrad(m, x, t, n=xc["smoothgrad"]["n"], noise=xc["smoothgrad"]["noise"])[0]
    return lambda m, x, t: gradientshap(m, x, bg, t, n_samples=xc["gradientshap"]["n_samples"])[0]


def _process_shift(model, imgs, man, subset, in_shap, shift, methods, xc, scfg, args, bg, dev, seed):
    sev = int(shift[3:])
    labels = man.label.to_numpy()
    rows = []
    for i in range(0, len(subset), BS):
        b = subset[i:i + BS]
        x = torch.from_numpy(np.ascontiguousarray(imgs[b])).to(dev).permute(0, 3, 1, 2).float().div_(255)
        x = _shift(x, sev, scfg, 100003 * sev + int(b[0])).contiguous()
        with torch.no_grad():
            pr = torch.softmax(model(x), 1)
        msp, pred = pr.max(1)
        y = torch.as_tensor(labels[b], device=dev)
        tgt = pred if args.target == "pred" else y
        masks = [fa.galaxy_mask(x[j]) for j in range(len(b))]
        for method in methods:
            keep = np.where(in_shap[i:i + BS])[0] if method == "gradientshap" else np.arange(len(b))
            if len(keep) == 0:
                continue
            ki = torch.as_tensor(keep, device=dev)
            xk, tk = x[ki], tgt[ki]
            if method == "gradcam":
                sal = torch.as_tensor(gradcam(model, xk, tk)[0], device=dev)
            elif method == "smoothgrad":
                sal = smoothgrad(model, xk, tk, n=xc["smoothgrad"]["n"], noise=xc["smoothgrad"]["noise"], seed=seed)[0]
            elif method == "gradientshap":
                sal = gradientshap(model, xk, bg, tk, n_samples=xc["gradientshap"]["n_samples"], seed=seed)[0]
            elif method == "random":
                sal = fa.random_map(len(keep), *x.shape[-2:], device=dev, seed=int(b[0]) + seed)
            else:
                sal = fa.centre_gauss_map(len(keep), *x.shape[-2:], device=dev)
            d, ins = fa.deletion_insertion(model, xk, sal, tk, steps=21, seed=seed)
            rd = fa.road(model, xk, sal, tk, xc["road_percentiles"], seed=seed)
            n_san = args.sanity_n if method != "gradientshap" else max(1, args.sanity_n // 3)
            sane = np.full(len(keep), np.nan)
            if method in ("gradcam", "smoothgrad", "gradientshap") and i < n_san:
                sane = fa.cascading_sanity(model, xk, tk, _map_fn(method, bg, xc), sal, seed=seed)
            for r, j in enumerate(keep):
                rows.append(dict(idx=int(man.idx.iloc[b[j]]), shift=shift, method=method, pred=int(pred[j]),
                                 correct=bool(pred[j] == y[j]), msp=float(msp[j]), del_auc=float(d[r]),
                                 ins_auc=float(ins[r]), road=float(rd[r]), ogsf=fa.ogsf(sal[r], masks[j]),
                                 sanity_sim=float(sane[r]) if i < n_san else np.nan))
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def run(args):
    xc = yaml.safe_load(open(args.xai_config))
    scfg = yaml.safe_load(open(args.shift_config))
    work = Path(args.work_dir or os.path.join(args.data_root or ".", "work"))
    out = Path(args.out)
    (out / "xai").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(work / "manifest.csv")
    imgs = np.load(work / "images_224.npy", mmap_mode="r")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = man.label.to_numpy()
    n_lvl = args.limit or xc["subset"]["per_level"]
    n_shap = min(n_lvl, args.limit or xc["subset"]["per_level_shap"])
    test = man.index[man.split == "test"].to_numpy()
    subset = _strat(test, labels, n_lvl, np.random.default_rng(0))
    shap_ids = set(_strat(subset, labels, n_shap, np.random.default_rng(1)).tolist())
    in_shap = np.array([s in shap_ids for s in subset])
    methods = args.methods or (list(xc["methods"]) + BASELINES)
    val = man.index[man.split == "val"].to_numpy()
    bg_ids = np.sort(np.random.default_rng(2).permutation(val)[:xc["gradientshap"]["background"]])
    bg = torch.from_numpy(np.ascontiguousarray(imgs[bg_ids])).to(dev).permute(0, 3, 1, 2).float().div_(255)
    for bb in args.backbone:
        for seed in args.seeds:
            ckp = out / "ckpt" / f"{bb}_s{seed}.pt"
            csv = out / "xai" / f"{bb}_s{seed}.csv"
            if not ckp.exists():
                print(f"[skip] no ckpt {ckp}")
                continue
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            model = build_model(bb, ck["dropout"], pretrained=False)
            model.load_state_dict(ck["state"])
            model = model.to(dev).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            df = pd.read_csv(csv) if csv.exists() and not args.force else pd.DataFrame(columns=COLS)
            for shift in args.shifts:
                have = set(df.loc[df["shift"] == shift, "method"])
                todo = [m for m in methods if m not in have]
                if not todo:
                    print(f"[skip] {bb}_s{seed} {shift}")
                    continue
                rows = _process_shift(model, imgs, man, subset, in_shap, shift, todo, xc, scfg, args, bg, dev, seed)
                df = pd.concat([df, pd.DataFrame(rows, columns=COLS)], ignore_index=True)
                df.to_csv(csv, index=False)  # resumable per shift
                print(f"[saved] {csv.name} {shift} methods={todo} rows={len(rows)}", flush=True)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

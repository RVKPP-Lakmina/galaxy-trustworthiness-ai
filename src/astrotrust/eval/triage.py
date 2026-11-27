"""Selective-classification triage: risk-coverage, AURC, tau selection, Workload@eps."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .failure import ALL_SCORES, SOFTMAX_THRESHOLD, auroc_f, compute_scores, fpr95

COLS = ["backbone", "seed", "shift", "score", "eps", "tau", "workload", "realised_risk",
        "coverage", "aurc", "auroc_f", "fpr95", "acc", "macro_f1", "ece"]
_FNAME = re.compile(r"^(?P<bb>.+)_s(?P<seed>\d+)_(?P<shift>sev\d+|real)\.npz$")


# ---------------------------------------------------------------- core maths
def risk_coverage(score, err):
    """Sort by descending score. Returns coverage[k]=k/N and risk[k]=errors in top k / k (k=1..N)."""
    score, err = np.asarray(score, float), np.asarray(err, float)
    o = np.argsort(-score, kind="stable")
    k = np.arange(1, len(score) + 1)
    return k / len(score), np.cumsum(err[o]) / k


def aurc(score, err) -> float:
    """Exact area under the risk-coverage curve = mean_k risk@k (discrete AURC)."""
    return float(risk_coverage(score, err)[1].mean()) if len(score) else float("nan")


def select_tau(score_val, err_val, eps: float) -> float:
    """Most permissive tau (accept if score>=tau) with selective risk <= eps on val.
    Ties are accepted together. Returns +inf when no feasible tau (nothing accepted)."""
    score_val, err_val = np.asarray(score_val, float), np.asarray(err_val, float)
    if len(score_val) == 0:
        return float("inf")
    o = np.argsort(-score_val, kind="stable")
    s, e = score_val[o], err_val[o]
    k = np.arange(1, len(s) + 1)
    risk = np.cumsum(e) / k
    last_of_group = np.r_[s[1:] != s[:-1], True]  # cut points that do not split ties
    ok = np.where(last_of_group & (risk <= eps + 1e-12))[0]
    return float(s[ok.max()]) if len(ok) else float("inf")


def apply_tau(score, err, tau) -> dict:
    """Workload = fraction deferred to humans (1-coverage); realised risk among accepted (nan if none)."""
    score, err = np.asarray(score, float), np.asarray(err, float)
    acc = score >= tau
    cov = float(acc.mean()) if len(score) else float("nan")
    risk = float(err[acc].mean()) if acc.any() else float("nan")
    return {"workload": 1.0 - cov, "realised_risk": risk, "coverage": cov}


def bootstrap_ci(fn, *arrays, n=1000, ci=0.95, seed=0):
    """Percentile bootstrap of fn(*arrays) resampling rows jointly. Returns (point, lo, hi)."""
    arrays = [np.asarray(a) for a in arrays]
    N = len(arrays[0])
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, N, N)
        vals[i] = fn(*[a[ix] for a in arrays])
    a = (1 - ci) / 2
    return float(fn(*arrays)), float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1 - a))


# ---------------------------------------------------------------- classification metrics
def _ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    out = 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def _macro_f1(y, p, n_classes=10):
    f = []
    for c in range(n_classes):
        if np.sum(y == c) == 0:
            continue
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


# ---------------------------------------------------------------- data loading
def load_preds(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["pred"] = d["logits"].argmax(1)
    d["correct"] = d["pred"] == d["y"]
    d["scores"] = compute_scores(d["logits"], d["mc_probs"] if "mc_probs" in d else None)
    return d


def discover(preds_dir):
    """-> {(backbone, seed): {shift: path}}"""
    out = {}
    for p in sorted(Path(preds_dir).glob("*.npz")):
        m = _FNAME.match(p.name)
        if m:
            out.setdefault((m["bb"], int(m["seed"])), {})[m["shift"]] = p
    return out


def _has(d, split):
    s = d.get("split")
    return s is not None and bool((np.asarray(s).astype(str) == split).any())


def _mask(d, split):
    """Rows of the given split; falls back to all rows for 'test' (e.g. real SDSS has no split)."""
    if _has(d, split):
        return np.asarray(d["split"]).astype(str) == split
    return np.ones(len(d["y"]), bool) if split == "test" else np.zeros(len(d["y"]), bool)


def _row(bb, seed, shift, score, eps, tau, d, m):
    sc = d["scores"][score][m]
    corr = d["correct"][m]
    r = apply_tau(sc, ~corr, tau)
    return dict(backbone=bb, seed=seed, shift=shift, score=score, eps=eps, tau=tau, **r,
                aurc=aurc(sc, ~corr), auroc_f=auroc_f(sc, corr), fpr95=fpr95(sc, corr),
                acc=float(corr.mean()), macro_f1=_macro_f1(d["y"][m], d["pred"][m]),
                ece=_ece(d["scores"]["msp"][m], corr.astype(float)))


def triage_tables(preds_dir, eps_list=(0.01, 0.02, 0.05), ref_shift="sev0"):
    """Returns (main_rows, retuned_rows). Main: tau from ref_shift val split, applied unchanged to test of
    each shift. Retuned: tau re-tuned on val of the same shift (only where that shift has a val split)."""
    main, retuned = [], []
    for (bb, seed), shifts in discover(preds_dir).items():
        if ref_shift not in shifts:
            continue
        ref = load_preds(shifts[ref_shift])
        mv = _mask(ref, "val")
        for shift, path in shifts.items():
            d = ref if shift == ref_shift else load_preds(path)
            mt = _mask(d, "test")
            for score in [s for s in ALL_SCORES if s in d["scores"] and s in ref["scores"]]:
                for eps in eps_list:
                    if score == "softmax_thr0.8":
                        tau = SOFTMAX_THRESHOLD
                    else:
                        tau = select_tau(ref["scores"][score][mv], ~ref["correct"][mv], eps)
                    main.append(_row(bb, seed, shift, score, eps, tau, d, mt))
                    if _has(d, "val") and score != "softmax_thr0.8":
                        mvs = _mask(d, "val")
                        t2 = select_tau(d["scores"][score][mvs], ~d["correct"][mvs], eps)
                        retuned.append(_row(bb, seed, shift, score, eps, t2, d, mt))
    return main, retuned


# ---------------------------------------------------------------- CLI
def add_parser(subparsers):
    p = subparsers.add_parser("triage", help="Risk-coverage / Workload@eps tables from preds npz")
    p.add_argument("--out", default="results", help="root containing preds/ ; tables go to <out>/tables")
    p.add_argument("--config", default="configs/triage.yaml")
    p.set_defaults(func=run)
    return p


def run(args):
    import pandas as pd
    import yaml
    cfg = yaml.safe_load(open(args.config)) if Path(args.config).exists() else {}
    eps = cfg.get("eps", [0.01, 0.02, 0.05])
    out = Path(args.out)
    main, retuned = triage_tables(out / "preds", eps)
    if not main:
        print(f"[triage] no preds found in {out / 'preds'} (need <bb>_s<seed>_sev0.npz etc.)")
        return 1
    (out / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(main, columns=COLS).to_csv(out / "tables" / "triage_long.csv", index=False)
    if retuned:
        pd.DataFrame(retuned, columns=COLS).to_csv(out / "tables" / "triage_retuned_long.csv", index=False)
    print(f"[triage] wrote {len(main)} rows -> {out / 'tables' / 'triage_long.csv'}")
    return 0

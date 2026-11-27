"""Statistics + hypothesis verdicts (H1a,H1b,H2,H3a,H3b,H3c). Degrades to 'inconclusive' on thin data."""
from __future__ import annotations

import glob
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..eval.triage import aurc, bootstrap_ci

ALPHA = 0.05
BASELINE_METHODS = ("random", "centre_gauss", "center_gauss", "centre")
VERDICT_COLS = ["hypothesis", "description", "stat_name", "statistic", "p", "ci_lo", "ci_hi", "n", "verdict", "note"]
SEV_RE = r"^sev\d+$"


def sev_num(s):
    s = str(s)
    return int(s[3:]) if s.startswith("sev") and s[3:].isdigit() else np.nan


def _v(h, desc, stat_name="", stat=np.nan, p=np.nan, lo=np.nan, hi=np.nan, n=0, verdict="inconclusive", note=""):
    return dict(hypothesis=h, description=desc, stat_name=stat_name, statistic=stat, p=p, ci_lo=lo, ci_hi=hi,
                n=n, verdict=verdict, note=note)


# ------------------------------------------------------------------ descriptive
def mean_sd_table(df, by, cols, n_boot=1000, seed=0):
    """mean, SD (ddof=1) over seeds and bootstrap 95% CI of the mean over seeds, per group."""
    rows = []
    for key, g in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["n_seeds"] = g["seed"].nunique() if "seed" in g else len(g)
        for c in cols:
            x = g[c].dropna().to_numpy(float)
            r[c + "_mean"] = x.mean() if len(x) else np.nan
            r[c + "_sd"] = x.std(ddof=1) if len(x) > 1 else np.nan
            if len(x) > 1:
                _, lo, hi = bootstrap_ci(np.mean, x, n=n_boot, seed=seed)
            else:
                lo = hi = np.nan
            r[c + "_ci_lo"], r[c + "_ci_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tests
def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return out
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = len(idx)
    run = 0.0
    for i, j in enumerate(idx):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def rm_anova(df, subject, within, dv):
    """One-way repeated-measures ANOVA (statsmodels AnovaRM). Returns dict or None if not estimable."""
    from statsmodels.stats.anova import AnovaRM
    wide = df.pivot_table(index=subject, columns=within, values=dv, aggfunc="mean").dropna()
    if wide.shape[0] < 3 or wide.shape[1] < 2:
        return None
    long = wide.reset_index().melt(id_vars=subject, var_name=within, value_name=dv)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = AnovaRM(long, dv, subject, within=[within]).fit().anova_table
        row = r.iloc[0]
        return dict(F=float(row["F Value"]), df1=float(row["Num DF"]), df2=float(row["Den DF"]),
                    p=float(row["Pr > F"]), n_subjects=int(wide.shape[0]), levels=list(wide.columns), wide=wide)
    except Exception:
        return None


def posthoc_pairwise(wide):
    """Paired t-tests for all level pairs, Holm-corrected. Shapiro on the paired differences (the residual of the
    pairwise model); Wilcoxon signed-rank fallback when normality is rejected."""
    rows = []
    for a, b in combinations(wide.columns, 2):
        d = (wide[a] - wide[b]).to_numpy(float)
        n = len(d)
        sh = float(sps.shapiro(d).pvalue) if n >= 3 and np.ptp(d) > 0 else np.nan
        use_w = (not np.isnan(sh)) and sh < ALPHA
        try:
            if use_w:
                p, test = float(sps.wilcoxon(d).pvalue), "wilcoxon"
            else:
                p, test = float(sps.ttest_rel(wide[a], wide[b]).pvalue), "paired_t"
        except Exception:
            p, test = np.nan, "failed"
        rows.append(dict(a=a, b=b, mean_diff=float(d.mean()), n=n, shapiro_p=sh, test=test, p=p))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].to_numpy())
    return out


def partial_corr(x, y, z):
    """Partial correlation of x,y given z via residuals. Returns (r, p, lo, hi, n); Fisher-z 95% CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.asarray(z, float).reshape(len(x), -1)
    ok = ~(np.isnan(x) | np.isnan(y) | np.isnan(Z).any(1))
    x, y, Z = x[ok], y[ok], Z[ok]
    n, k = len(x), Z.shape[1]
    nan = (np.nan, np.nan, np.nan, np.nan, n)
    if n < k + 4 or np.std(x) == 0 or np.std(y) == 0:
        return nan
    A = np.c_[np.ones(n), Z]
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return nan
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = n - 2 - k
    t = r * np.sqrt(df / max(1e-12, 1 - r * r))
    p = float(2 * sps.t.sf(abs(t), df))
    zf, se = np.arctanh(np.clip(r, -0.999999, 0.999999)), 1 / np.sqrt(n - 3 - k)
    return r, p, float(np.tanh(zf - 1.96 * se)), float(np.tanh(zf + 1.96 * se)), n


def _trend(df, unit_cols, level_col, value, sign=+1):
    """Per-unit Spearman(level, sign*value). Returns dict or None."""
    rhos = []
    for _, g in df.groupby(unit_cols):
        gg = g.groupby(level_col)[value].mean().dropna()
        if len(gg) >= 3 and gg.nunique() > 1:
            rhos.append(sign * sps.spearmanr(gg.index, gg.values)[0])
    m = df.groupby(level_col)[value].mean().dropna().sort_index()
    if len(m) < 3:
        return None
    mono = bool(np.all(np.diff(sign * m.values) >= -1e-12))
    rhos = np.array(rhos, float)
    rhos = rhos[~np.isnan(rhos)]
    if len(rhos) >= 3:
        if np.std(rhos) > 0:
            p = float(sps.ttest_1samp(rhos, 0).pvalue)
        else:
            p = 0.0 if rhos.mean() != 0 else 1.0
        _, lo, hi = bootstrap_ci(np.mean, rhos, n=1000)
        return dict(rho=float(rhos.mean()), p=p, lo=lo, hi=hi, n=len(rhos), monotone=mono, how="units")
    rho, p = sps.spearmanr(m.index, sign * m.values)
    return dict(rho=float(rho), p=float(p), lo=np.nan, hi=np.nan, n=len(m), monotone=mono, how="levels")


def _trend_verdict(h, desc, t):
    if t is None:
        return _v(h, desc, "mean Spearman rho", note="insufficient severity levels")
    if t["how"] == "levels":
        note = f"<3 units; levels-only test over {t['n']} severities; monotone={t['monotone']}"
        verdict = "inconclusive"  # <3 independent units: descriptive only
    else:
        note = f"{t['n']} units; monotone(mean curve)={t['monotone']}"
        verdict = ("supported" if t["rho"] > 0 and t["p"] < ALPHA and t["lo"] > 0 else
                   "rejected" if t["p"] < ALPHA and t["rho"] <= 0 else "inconclusive")
    return _v(h, desc, "mean Spearman rho", t["rho"], t["p"], t["lo"], t["hi"], t["n"], verdict, note)


# ------------------------------------------------------------------ hypotheses on triage_long
def h1a(tl):
    desc = "MSP workload > energy and MCD workload at matched eps"
    sev = tl[tl["shift"].astype(str).str.match(SEV_RE)]
    if sev.empty:
        return _v("H1a", desc, note="no severity rows"), pd.DataFrame()
    wl = sev.groupby(["backbone", "seed", "score"])["workload"].mean().unstack("score")
    details, ps = [], []
    for other in ("neg_energy", "mcd_msp"):
        if "msp" not in wl or other not in wl:
            details.append(dict(comparison=f"msp-{other}", n=0, mean_diff=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan))
            ps.append(np.nan)
            continue
        d = (wl["msp"] - wl[other]).dropna().to_numpy(float)
        p, lo, hi = np.nan, np.nan, np.nan
        if len(d) >= 3 and np.std(d) > 0:
            p = float(sps.ttest_1samp(d, 0, alternative="greater").pvalue)
            _, lo, hi = bootstrap_ci(np.mean, d, n=1000)
        details.append(dict(comparison=f"msp-{other}", n=len(d), mean_diff=float(d.mean()) if len(d) else np.nan,
                            ci_lo=lo, ci_hi=hi, p=p))
        ps.append(p)
    det = pd.DataFrame(details)
    det["p_holm"] = holm(ps)
    n = int(det["n"].min())
    md = float(det["mean_diff"].mean()) if det["mean_diff"].notna().any() else np.nan
    if det["p_holm"].isna().any():
        return _v("H1a", desc, "mean workload diff (MSP-other)", md, n=n,
                  note="need >=3 backbone/seed units for a paired test (descriptive diff only)"), det
    pm = float(det["p_holm"].max())
    verdict = "supported" if (det["mean_diff"] > 0).all() and pm < ALPHA and (det["ci_lo"] > 0).all() else "inconclusive"
    return _v("H1a", desc, "mean workload diff (MSP-other)", md, pm, float(det["ci_lo"].min()),
              float(det["ci_hi"].max()), n, verdict, "one-sided paired t, Holm over 2 comparisons"), det


def h1b(tl):
    desc = "Workload (MSP) rises monotonically with severity"
    d = tl[(tl["score"] == "msp") & tl["shift"].astype(str).str.match(SEV_RE)].copy()
    if d.empty:
        return _v("H1b", desc, note="no data")
    d["sev"] = d["shift"].map(sev_num)
    d["unit"] = d["backbone"].astype(str) + "_" + d["seed"].astype(str)  # eps averaged: not independent
    return _trend_verdict("H1b", desc, _trend(d, ["unit"], "sev", "workload"))


def h2(tl):
    desc = "Backbone differences in AUROC_f and AURC exceed seed variation (RM-ANOVA)"
    d = tl[tl["score"] == "msp"].drop_duplicates(["backbone", "seed", "shift"])
    d = d[d["shift"].astype(str).str.match(SEV_RE)]
    rows, post = [], []
    for met in ("auroc_f", "aurc"):
        r = rm_anova(d, "seed", "backbone", met) if len(d) else None
        if r is None:
            continue
        ph = posthoc_pairwise(r["wide"])
        ph.insert(0, "metric", met)
        post.append(ph)
        rows.append(dict(metric=met, F=r["F"], df1=r["df1"], df2=r["df2"], p=r["p"], n_seeds=r["n_subjects"],
                         backbones=",".join(map(str, r["levels"]))))
    anova = pd.DataFrame(rows)
    ph = pd.concat(post, ignore_index=True) if post else pd.DataFrame()
    if anova.empty:
        return _v("H2", desc, "F (RM-ANOVA)", note="need >=2 backbones and >=3 common seeds"), anova, ph
    anova["p_holm"] = holm(anova["p"].to_numpy())
    worst = float(anova["p_holm"].max())
    if len(anova) < 2:
        verdict = "inconclusive"
    else:
        verdict = "supported" if worst < ALPHA else ("rejected" if anova["n_seeds"].min() >= 5 else "inconclusive")
    return _v("H2", desc, "min F over AUROC_f/AURC", float(anova["F"].min()), worst, n=int(anova["n_seeds"].min()),
              verdict=verdict, note="p = worst Holm-adjusted across metrics; subjects = seeds"), anova, ph


# ------------------------------------------------------------------ xai
def load_xai(xai_dir):
    parts = []
    for f in sorted(glob.glob(str(Path(xai_dir) / "*.csv"))):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        stem = Path(f).stem
        m = stem.rsplit("_s", 1)
        if len(m) == 2 and m[1].isdigit():
            d["backbone"], d["seed"] = m[0], int(m[1])
        else:
            d["backbone"], d["seed"] = stem, 0
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _real(x):
    return x[~x["method"].isin(BASELINE_METHODS)]


def h3a(xai):
    desc = "Faithfulness (ins_auc - del_auc) falls with severity"
    if xai.empty or not {"ins_auc", "del_auc", "method", "shift"} <= set(xai.columns):
        return _v("H3a", desc, "mean Spearman rho (falls)", note="no xai data")
    d = _real(xai)
    d = d[d["shift"].astype(str).str.match(SEV_RE)].copy()
    if d.empty:
        return _v("H3a", desc, note="no severity rows")
    d["sev"] = d["shift"].map(sev_num)
    d["faith"] = d["ins_auc"] - d["del_auc"]
    d["unit"] = d["backbone"].astype(str) + "_" + d["seed"].astype(str) + "_" + d["method"].astype(str)
    return _trend_verdict("H3a", desc, _trend(d, ["unit"], "sev", "faith", sign=-1))


def _ogsf_drop(d):
    """OGSF at lowest severity minus OGSF at this row (same sample); fallback -ogsf."""
    if d["sev"].nunique() > 1:
        key = ["backbone", "seed", "method", "idx"]
        lo = d[d["sev"] == d["sev"].min()]
        base = lo.drop_duplicates(key).set_index(key)["ogsf"]
        b = base.reindex(pd.MultiIndex.from_frame(d[key])).to_numpy(float)
        drop = b - d["ogsf"].to_numpy(float)
        if np.isfinite(drop).sum() >= 10:
            return drop, "ogsf(min severity) - ogsf, same sample"
    return -d["ogsf"].to_numpy(float), "-ogsf (no baseline-severity pairs)"


def h3b(xai):
    desc = "Partial corr(OGSF drop, misclassification | MSP) > 0"
    if xai.empty or not {"ogsf", "correct", "msp", "method"} <= set(xai.columns):
        return _v("H3b", desc, "partial r", note="no xai data"), pd.DataFrame()
    d = _real(xai).copy()
    d["sev"] = d["shift"].map(sev_num).fillna(0)
    rows = []
    for m, g in d.groupby("method"):
        drop, how = _ogsf_drop(g)
        err = (~g["correct"].astype(bool)).astype(float).to_numpy()
        r, p, lo, hi, n = partial_corr(drop, err, g["msp"].to_numpy(float))
        rows.append(dict(method=m, r=r, p=p, ci_lo=lo, ci_hi=hi, n=n, drop_def=how))
    det = pd.DataFrame(rows).dropna(subset=["r"]) if rows else pd.DataFrame()
    if det.empty:
        return _v("H3b", desc, "partial r", note="too few rows / no variance"), det
    det["p_holm"] = holm(det["p"].to_numpy())
    b = det.sort_values("p").iloc[0]
    sup = b["r"] > 0 and b["ci_lo"] > 0 and b["p_holm"] < ALPHA
    rej = b["ci_hi"] < 0
    return _v("H3b", desc, f"partial r ({b['method']})", float(b["r"]), float(b["p_holm"]), float(b["ci_lo"]),
              float(b["ci_hi"]), int(b["n"]), "supported" if sup else "rejected" if rej else "inconclusive",
              f"best of {len(det)} methods, Holm; drop = {b['drop_def']}"), det


def _split_map(x, preds_dir):
    """Per-row split from preds npz when available, else deterministic idx-hash 50/50 (val/test)."""
    mp = {}
    for (bb, sd), _ in x.groupby(["backbone", "seed"]):
        for f in sorted(glob.glob(str(Path(preds_dir) / f"{bb}_s{sd}_sev*.npz"))):
            z = np.load(f)
            if "split" in z.files:
                for i, s in zip(z["idx"], z["split"].astype(str)):
                    mp.setdefault((bb, sd, int(i)), s)
    if mp:
        keys = zip(x["backbone"], x["seed"], x["idx"].astype(int))
        return np.array([mp.get(k, "") for k in keys]), "preds npz splits"
    h = (x["idx"].astype(np.int64).to_numpy() * 2654435761 % 2**32) % 2
    return np.where(h == 0, "val", "test"), "fallback idx-hash 50/50 split (no preds npz)"


def h3c(xai, preds_dir="results/preds", n_boot=1000):
    from sklearn.linear_model import LogisticRegression
    desc = "Adding explanation features to failure score lowers AURC on held-out data"
    feats = [c for c in ("ogsf", "ins_auc", "del_auc", "road") if not xai.empty and c in xai.columns]
    if xai.empty or not feats or not {"correct", "msp", "idx", "method"} <= set(xai.columns):
        return _v("H3c", desc, "delta AURC", note="no xai data"), pd.DataFrame()
    d = _real(xai).reset_index(drop=True)
    sp, how = _split_map(d, preds_dir)
    d["_split"] = sp

    def X(df, use):
        ms = np.clip(df["msp"].to_numpy(float), 1e-6, 1 - 1e-6)
        cols = [np.log(ms / (1 - ms))]
        if use:
            cols += [((df[f] - mu[f]) / sd[f]).to_numpy(float) for f in feats]
        return np.column_stack(cols)

    rows = []
    for m, g in d.groupby("method"):
        g = g.dropna(subset=feats + ["msp"])
        va, te = g[g["_split"] == "val"], g[g["_split"] == "test"]
        ev, et = (~va["correct"].astype(bool)).to_numpy(), (~te["correct"].astype(bool)).to_numpy()
        if len(va) < 30 or len(te) < 30 or ev.all() or not ev.any() or et.all() or not et.any():
            rows.append(dict(method=m, n_val=len(va), n_test=len(te), delta_aurc=np.nan))
            continue
        mu, sd = va[feats].mean(), va[feats].std().replace(0, 1).fillna(1)
        base = LogisticRegression(max_iter=1000).fit(X(va, False), ev)
        comb = LogisticRegression(max_iter=1000).fit(X(va, True), ev)
        sb, sc = -base.decision_function(X(te, False)), -comb.decision_function(X(te, True))
        pt, lo, hi = bootstrap_ci(lambda a, b, e: aurc(a, e) - aurc(b, e), sc, sb, et, n=n_boot)
        rows.append(dict(method=m, n_val=len(va), n_test=len(te), aurc_base=aurc(sb, et), aurc_comb=aurc(sc, et),
                         delta_aurc=pt, ci_lo=lo, ci_hi=hi, features=",".join(feats), split=how))
    det = pd.DataFrame(rows)
    good = det.dropna(subset=["delta_aurc"])
    if good.empty:
        return _v("H3c", desc, "delta AURC (comb-base)", note=f"too few val/test rows ({how})"), det
    pref = good[good["method"] == "gradcam"]
    b = pref.iloc[0] if len(pref) else good.iloc[0]
    verdict = "supported" if b["ci_hi"] < 0 else "rejected" if b["ci_lo"] > 0 else "inconclusive"
    return _v("H3c", desc, f"delta AURC ({b['method']})", float(b["delta_aurc"]), np.nan, float(b["ci_lo"]),
              float(b["ci_hi"]), int(b["n_test"]), verdict, f"logistic combiner fit on val only; {how}"), det


# ------------------------------------------------------------------ driver
def run_all(out="results", xai_dir=None, preds_dir=None, n_boot=1000):
    out = Path(out)
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    tl_path = tdir / "triage_long.csv"
    tl = pd.read_csv(tl_path) if tl_path.exists() else pd.DataFrame()
    xai = load_xai(xai_dir or out / "xai")
    verdicts = []
    if tl.empty:
        for h, dsc in [("H1a", "MSP workload > energy/MCD"), ("H1b", "workload rises with severity"),
                       ("H2", "backbone > seed variation")]:
            verdicts.append(_v(h, dsc, note=f"missing {tl_path}"))
    else:
        mets = [c for c in ("workload", "realised_risk", "coverage", "aurc", "auroc_f", "fpr95", "acc", "macro_f1",
                            "ece") if c in tl]
        mean_sd_table(tl, ["backbone", "shift", "score", "eps"], mets, n_boot).to_csv(
            tdir / "stats_mean_sd.csv", index=False)
        v, det = h1a(tl)
        verdicts.append(v)
        if len(det):
            det.to_csv(tdir / "stats_h1a.csv", index=False)
        verdicts.append(h1b(tl))
        v, an, ph = h2(tl)
        verdicts.append(v)
        if len(an):
            an.to_csv(tdir / "stats_anova.csv", index=False)
        if len(ph):
            ph.to_csv(tdir / "stats_posthoc.csv", index=False)
    verdicts.append(h3a(xai))
    v, det = h3b(xai)
    verdicts.append(v)
    if len(det):
        det.to_csv(tdir / "stats_h3b.csv", index=False)
    v, det = h3c(xai, preds_dir or out / "preds", n_boot)
    verdicts.append(v)
    if len(det):
        det.to_csv(tdir / "stats_h3c.csv", index=False)
    vd = pd.DataFrame(verdicts, columns=VERDICT_COLS)
    vd.to_csv(tdir / "h_verdicts.csv", index=False)
    return vd

"""CLI stage `report`: PNG figures in <out>/figures and <out>/tables/rq_traceability.csv. Skips what is missing."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import BASELINE_METHODS, load_xai, sev_num

SEV_RE = r"^sev\d+$"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[report] wrote {path}")
    return str(path)


def _band(ax, g, col, label, **kw):
    """Plot mean over seeds with +-SD band against severity."""
    s = g.groupby("sev")[col].agg(["mean", "std"]).sort_index()
    ax.plot(s.index, s["mean"], marker="o", label=label, **kw)
    if s["std"].notna().any():
        ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.15)


def fig_workload(tl, figdir):
    plt = _plt()
    d = tl[tl["shift"].astype(str).str.match(SEV_RE)].copy()
    if d.empty:
        return None
    d["sev"] = d["shift"].map(sev_num)
    eps_list = sorted(d["eps"].unique())
    fig, axs = plt.subplots(1, len(eps_list), figsize=(4.5 * len(eps_list), 3.8), squeeze=False, sharey=True)
    for ax, e in zip(axs[0], eps_list):
        for sc, g in d[d["eps"] == e].groupby("score"):
            _band(ax, g, "workload", sc)
        ax.set(title=f"eps={e}", xlabel="severity", xticks=sorted(d["sev"].unique()))
    axs[0][0].set_ylabel("Workload (deferred fraction)")
    axs[0][-1].legend(fontsize=7)
    return _save(fig, figdir / "workload_vs_severity.png")


def fig_aurc_auroc(tl, figdir):
    plt = _plt()
    d = tl[(tl["score"] == "msp") & tl["shift"].astype(str).str.match(SEV_RE)].drop_duplicates(
        ["backbone", "seed", "shift"]).copy()
    if d.empty:
        return None
    d["sev"] = d["shift"].map(sev_num)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, col in zip(axs, ("auroc_f", "aurc")):
        for bb, g in d.groupby("backbone"):
            _band(ax, g, col, bb)
        ax.set(xlabel="severity", ylabel=col.upper() if col == "aurc" else "AUROC_f (MSP)", xticks=sorted(d["sev"].unique()))
    axs[0].legend(fontsize=7)
    return _save(fig, figdir / "auroc_aurc_vs_severity.png")


def fig_backbones(tl, figdir):
    plt = _plt()
    d = tl[tl["score"] == "msp"].drop_duplicates(["backbone", "seed", "shift"])
    d = d[d["shift"].astype(str).str.match(SEV_RE)]
    if d.empty:
        return None
    cols = [c for c in ("acc", "macro_f1", "auroc_f", "aurc", "ece") if c in d]
    per = d.groupby(["backbone", "seed"])[cols].mean()
    m, s = per.groupby("backbone").mean(), per.groupby("backbone").std()
    fig, axs = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3.6))
    for ax, c in zip(np.atleast_1d(axs), cols):
        ax.bar(m.index, m[c], yerr=s[c].fillna(0), capsize=3)
        ax.set_title(c)
        ax.tick_params(axis="x", rotation=45)
    return _save(fig, figdir / "backbone_comparison.png")


def fig_faith(xai, figdir):
    plt = _plt()
    if xai.empty or "method" not in xai:
        return None
    d = xai[xai["shift"].astype(str).str.match(SEV_RE)].copy()
    if d.empty:
        return None
    d["sev"] = d["shift"].map(sev_num)
    cols = [c for c in ("del_auc", "ins_auc", "road", "ogsf") if c in d]
    fig, axs = plt.subplots(1, len(cols), figsize=(3.6 * len(cols), 3.6), squeeze=False)
    for ax, c in zip(axs[0], cols):
        for m, g in d.groupby("method"):
            base = m in BASELINE_METHODS
            _band(ax, g, c, m, linestyle="--" if base else "-", color="grey" if base else None)
        ax.set(title=c, xlabel="severity", xticks=sorted(d["sev"].unique()))
    axs[0][-1].legend(fontsize=6)
    return _save(fig, figdir / "faithfulness_vs_severity.png")


def _preds(out):
    return sorted(glob.glob(str(Path(out) / "preds" / "*_s*_sev*.npz")))


def fig_risk_coverage(out, figdir):
    plt = _plt()
    from ..eval.triage import _FNAME, _mask, load_preds, risk_coverage
    files = _preds(out)
    if not files:
        print("[report] no preds npz: skipping risk-coverage / reliability")
        return None
    by = {}
    for f in files:
        m = _FNAME.match(Path(f).name)
        if m:
            by.setdefault((m["bb"], int(m["seed"])), {})[m["shift"]] = f
    (bb, seed), shifts = sorted(by.items())[0]
    fig, ax = plt.subplots(figsize=(5, 4))
    for sh, f in sorted(shifts.items()):
        d = load_preds(f)
        m = _mask(d, "test")
        cov, risk = risk_coverage(d["scores"]["msp"][m], ~d["correct"][m])
        ax.plot(cov, risk, label=sh)
    ax.set(xlabel="coverage", ylabel="selective risk", title=f"{bb} seed {seed} (MSP)")
    ax.legend(fontsize=7)
    return _save(fig, figdir / "risk_coverage.png")


def fig_reliability(out, figdir, bins=10):
    plt = _plt()
    from ..eval.triage import _mask, load_preds
    files = [f for f in _preds(out) if f.endswith("_sev0.npz")]
    if not files:
        return None
    d = load_preds(files[0])
    m = _mask(d, "test")
    conf, corr = d["scores"]["msp"][m], d["correct"][m]
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    xs, ys = [], []
    for i in range(bins):
        k = b == i
        if k.any():
            xs.append(conf[k].mean()); ys.append(corr[k].mean())
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(xs, ys, marker="o")
    ax.set(xlabel="confidence (MSP)", ylabel="accuracy", title=f"Reliability: {Path(files[0]).stem}")
    return _save(fig, figdir / "reliability.png")


TRACE = [
    ("RQ1", "Does failure-score choice change expert workload under shift?", "workload_vs_severity.png;auroc_aurc_vs_severity.png", "triage_long.csv;stats_mean_sd.csv"),
    ("RQ2", "Do backbones differ beyond seed variation?", "backbone_comparison.png;reliability.png", "stats_anova.csv;stats_posthoc.csv"),
    ("RQ3", "Are explanations faithful and useful for failure detection?", "faithfulness_vs_severity.png", "stats_h3b.csv;stats_h3c.csv"),
    ("RO", "Risk-controlled selective-prediction triage", "risk_coverage.png", "triage_long.csv;triage_retuned_long.csv"),
    ("H1a", "MSP workload > energy/MCD", "workload_vs_severity.png", "stats_h1a.csv;h_verdicts.csv"),
    ("H1b", "Workload rises with severity", "workload_vs_severity.png", "h_verdicts.csv"),
    ("H2", "Backbone > seed variation", "auroc_aurc_vs_severity.png;backbone_comparison.png", "stats_anova.csv;stats_posthoc.csv;h_verdicts.csv"),
    ("H3a", "Faithfulness falls with severity", "faithfulness_vs_severity.png", "h_verdicts.csv"),
    ("H3b", "OGSF drop ~ misclassification | MSP", "faithfulness_vs_severity.png", "stats_h3b.csv;h_verdicts.csv"),
    ("H3c", "Explanation feature lowers AURC", "", "stats_h3c.csv;h_verdicts.csv"),
]


def write_traceability(out):
    out = Path(out)
    rows = []
    for k, q, figs, tabs in TRACE:
        f_ex = [f for f in figs.split(";") if f and (out / "figures" / f).exists()]
        t_ex = [t for t in tabs.split(";") if (out / "tables" / t).exists()]
        rows.append(dict(item=k, question=q, figures=";".join(f"figures/{f}" for f in f_ex),
                         tables=";".join(f"tables/{t}" for t in t_ex),
                         missing=";".join([f for f in figs.split(";") if f and f not in f_ex] +
                                          [t for t in tabs.split(";") if t not in t_ex])))
    p = out / "tables" / "rq_traceability.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(p, index=False)
    print(f"[report] wrote {p}")


def make_report(out="results", xai_dir=None):
    out = Path(out)
    figdir = out / "figures"
    tp = out / "tables" / "triage_long.csv"
    tl = pd.read_csv(tp) if tp.exists() else pd.DataFrame()
    xai = load_xai(xai_dir or out / "xai")
    steps = [lambda: fig_risk_coverage(out, figdir), lambda: fig_reliability(out, figdir)]
    if not tl.empty:
        steps += [lambda: fig_workload(tl, figdir), lambda: fig_aurc_auroc(tl, figdir), lambda: fig_backbones(tl, figdir)]
    steps.append(lambda: fig_faith(xai, figdir))
    for s in steps:
        try:
            s()
        except Exception as e:  # one broken figure must not stop the report
            print(f"[report] figure skipped: {type(e).__name__}: {e}")
    write_traceability(out)


def add_parser(sub, name="report"):
    p = sub.add_parser(name, help="Figures + RQ traceability table")
    p.add_argument("--out", default="results")
    p.add_argument("--xai-dir", default=None)
    p.set_defaults(func=run)
    return p


def run(args):
    make_report(args.out, getattr(args, "xai_dir", None))
    return 0

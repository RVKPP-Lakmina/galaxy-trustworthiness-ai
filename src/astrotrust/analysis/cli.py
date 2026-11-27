"""CLI stage `stats`."""
from __future__ import annotations


def add_parser(sub, name="stats"):
    p = sub.add_parser(name, help="Mean/SD, bootstrap CIs, RM-ANOVA, hypothesis verdicts")
    p.add_argument("--out", default="results", help="root containing tables/, xai/, preds/")
    p.add_argument("--xai-dir", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    p.set_defaults(func=run)
    return p


def run(args):
    from .stats import run_all
    vd = run_all(args.out, getattr(args, "xai_dir", None), None, getattr(args, "n_boot", 1000))
    print(vd[["hypothesis", "statistic", "p", "ci_lo", "ci_hi", "verdict"]].to_string(index=False))
    return 0

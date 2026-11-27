"""CLI: python -m astrotrust <stage> [...]. Other stages register via STAGES in their own modules.

Optional stage modules are imported lazily; each must expose `add_parser(sub)` that registers
its subparser with `set_defaults(func=callable(args))`, or `main(argv)`.
"""
from __future__ import annotations
import argparse
import importlib

# stage -> module that provides it (imported lazily, ignored if missing)
STAGES = {
    "train": "astrotrust.train",
    "infer": "astrotrust.eval.inference",
    "triage": "astrotrust.eval.triage",
    "xai": "astrotrust.xai.cli",
    "stats": "astrotrust.analysis.cli",
    "report": "astrotrust.analysis.report",
    "app": "astrotrust.app.cli",
}


def _prepare(a):
    from .data.manifest import prepare, load_cfg
    prepare(load_cfg(a.config), a.data_root, a.work, a.limit, force=a.force)


def _audit(a):
    from .data.manifest import load_cfg
    from .data.quality import audit
    audit(load_cfg(a.config), a.work, a.out)


def _crossmatch(a):
    from .data.manifest import load_cfg
    from .data.sdss_crossmatch import crossmatch
    crossmatch(load_cfg(a.config), a.work, a.limit, a.workers, a.rate, not a.no_gz2)


def main(argv=None):
    p = argparse.ArgumentParser(prog="astrotrust")
    sub = p.add_subparsers(dest="stage", required=True)

    def common(sp):
        sp.add_argument("--config", default="configs/data.yaml")
        sp.add_argument("--work", default=None)
        sp.add_argument("--out", default="results")

    sp = sub.add_parser("prepare", help="resize to 224 memmap + manifest")
    common(sp)
    sp.add_argument("--data-root", default=None)
    sp.add_argument("--limit", type=int, default=None)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=_prepare)
    sp = sub.add_parser("audit", help="data quality checks")
    common(sp)
    sp.set_defaults(func=_audit)
    sp = sub.add_parser("crossmatch", help="fetch SDSS cutouts")
    common(sp)
    sp.add_argument("--limit", type=int, default=None)
    sp.add_argument("--workers", type=int, default=8)
    sp.add_argument("--rate", type=float, default=8.0, help="max requests/s")
    sp.add_argument("--no-gz2", action="store_true")
    sp.set_defaults(func=_crossmatch)

    for name, mod in STAGES.items():
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        if hasattr(m, "add_parser"):
            import inspect
            if len(inspect.signature(m.add_parser).parameters) >= 2:
                m.add_parser(sub, name)
            else:
                m.add_parser(sub)
        elif hasattr(m, "STAGES") and name in m.STAGES:
            sp = sub.add_parser(name)
            sp.add_argument("rest", nargs=argparse.REMAINDER)
            sp.set_defaults(func=lambda a, f=m.STAGES[name]: f(a.rest))

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()

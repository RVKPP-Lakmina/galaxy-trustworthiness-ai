import argparse

import numpy as np

from astrotrust.eval import triage as T
from astrotrust.eval.failure import auroc_f, compute_scores, fpr95


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    score = rng.random(n)
    err = rng.random(n) > (0.3 + 0.7 * score)  # low score -> more errors
    return score, err


def test_aurc_bruteforce():
    s, e = _toy(60)
    o = np.argsort(-s, kind="stable")
    brute = np.mean([e[o[:k]].mean() for k in range(1, len(s) + 1)])
    assert abs(T.aurc(s, e) - brute) < 1e-12


def test_aurc_perfect_and_worst():
    s = np.arange(10.0)
    assert T.risk_coverage(s, s < 5)[1][:5].max() == 0.0  # top half error-free
    assert T.aurc(s, s < 5) < T.aurc(s, s >= 5)


def test_tau_val_risk_le_eps_and_most_permissive():
    s, e = _toy(1000)
    for eps in (0.01, 0.02, 0.05, 0.2):
        tau = T.select_tau(s, e, eps)
        r = T.apply_tau(s, e, tau)
        if np.isfinite(tau):
            assert r["realised_risk"] <= eps + 1e-12
            # any strictly more permissive threshold (next lower score) violates eps
            lower = s[s < tau]
            if len(lower):
                assert T.apply_tau(s, e, lower.max())["realised_risk"] > eps


def test_no_feasible_tau():
    s = np.linspace(0, 1, 20)
    e = np.ones(20, bool)
    tau = T.select_tau(s, e, 0.01)
    assert tau == np.inf
    r = T.apply_tau(s, e, tau)
    assert r["workload"] == 1.0 and r["coverage"] == 0.0 and np.isnan(r["realised_risk"])


def test_ties_not_split():
    s = np.array([1.0, 1.0, 1.0, 0.5])
    e = np.array([False, True, False, False])
    # a size-1 prefix (risk 0) would split the tie, so eps=0 is infeasible
    assert np.isinf(T.select_tau(s, e, 0.0))
    assert T.select_tau(s, e, 0.3) == 0.5  # all four: risk 0.25


def test_auroc_fpr95():
    s = np.r_[np.linspace(0.6, 1, 50), np.linspace(0, 0.4, 20)]
    corr = np.r_[np.ones(50, bool), np.zeros(20, bool)]
    assert auroc_f(s, corr) == 1.0
    assert fpr95(s, corr) == 0.0
    assert abs(auroc_f(np.zeros(70), corr) - 0.5) < 1e-12


def test_scores_shapes():
    rng = np.random.default_rng(0)
    lg = rng.normal(size=(8, 10)); mc = rng.dirichlet(np.ones(10), size=(5, 8))
    sc = compute_scores(lg, mc)
    assert {"msp", "neg_energy", "mcd_msp", "neg_mcd_entropy", "softmax_thr0.8", "mcd_entropy"} <= set(sc)
    assert all(v.shape == (8,) for v in sc.values())


def make_synthetic_preds(out_dir, backbones=("resnet34",), seeds=(0,), n=600):
    """Write synthetic preds npz per CONTRACT; confidence degrades with severity."""
    import pathlib
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for bb in backbones:
        for seed in seeds:
            for shift in ["sev0", "sev1", "sev2", "sev3", "sev4", "real"]:
                rng = np.random.default_rng(seed * 100 + hash(shift) % 97)
                sev = 5 if shift == "real" else int(shift[-1])
                y = rng.integers(0, 10, n)
                margin = rng.gamma(2.0, 2.0 - 0.3 * sev, n)
                logits = rng.normal(0, 1, (n, 10)).astype(np.float32)
                logits[np.arange(n), y] += margin
                p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                mc = np.stack([(p + rng.normal(0, 0.03, p.shape)).clip(1e-4) for _ in range(30)])
                mc = (mc / mc.sum(2, keepdims=True)).astype(np.float16)
                split = np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4)) \
                    if shift != "real" else np.array(["test"] * n)
                np.savez(out_dir / f"{bb}_s{seed}_{shift}.npz", logits=logits, mc_probs=mc, y=y,
                         idx=np.arange(n), split=split)


def test_end_to_end(tmp_path):
    make_synthetic_preds(tmp_path / "preds", seeds=(0, 1))
    import pandas as pd
    rc = T.run(argparse.Namespace(out=str(tmp_path), config="configs/triage.yaml"))
    assert rc == 0
    df = pd.read_csv(tmp_path / "tables" / "triage_long.csv")
    assert list(df.columns) == T.COLS
    sev0 = df[(df["shift"] == "sev0") & (df.score == "msp")]
    # tau fixed on val; realised risk on test is close to eps at sev0 (not hard-guaranteed on test)
    assert (sev0.realised_risk.dropna() <= sev0.eps + 0.1).all()
    assert df.workload.between(0, 1).all()
    assert (tmp_path / "tables" / "triage_retuned_long.csv").exists()


def test_bootstrap_ci():
    s, e = _toy(200)
    pt, lo, hi = T.bootstrap_ci(T.aurc, s, e, n=100)
    assert lo <= pt <= hi

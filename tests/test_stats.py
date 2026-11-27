import numpy as np
import pandas as pd

from astrotrust.analysis import report, stats


def _triage(tmp, backbones=("a", "b", "c"), seeds=(0, 1, 2, 3)):
    rng = np.random.default_rng(0)
    rows = []
    for bi, bb in enumerate(backbones):
        for s in seeds:
            for sev in range(5):
                for sc, off in (("msp", 0.2), ("neg_energy", 0.0), ("mcd_msp", 0.05)):
                    for eps in (0.01, 0.05):
                        rows.append(dict(backbone=bb, seed=s, shift=f"sev{sev}", score=sc, eps=eps, tau=0.9,
                                         workload=0.2 + 0.1 * sev + off + rng.normal(0, 0.01), realised_risk=0.01,
                                         coverage=0.5, aurc=0.1 + 0.05 * bi + rng.normal(0, 0.003),
                                         auroc_f=0.8 - 0.05 * bi + rng.normal(0, 0.003), fpr95=0.5, acc=0.8,
                                         macro_f1=0.7, ece=0.05))
    (tmp / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tmp / "tables" / "triage_long.csv", index=False)


def _xai(tmp, n=400):
    rng = np.random.default_rng(1)
    (tmp / "xai").mkdir(parents=True, exist_ok=True)
    rows = []
    for sev in range(5):
        for m in ("gradcam", "random"):
            for i in range(n):
                msp = rng.uniform(0.3, 1)
                ogsf = rng.uniform(0, 1)
                err = rng.random() < (1 - msp) * 0.8 + (0.3 - 0.3 * ogsf)
                rows.append(dict(idx=i, shift=f"sev{sev}", method=m, pred=0, correct=not err, msp=msp,
                                 del_auc=0.3 + 0.05 * sev, ins_auc=0.7 - 0.05 * sev, road=0.5, ogsf=ogsf, sanity_sim=0.1))
    for sd in range(3):
        pd.DataFrame(rows).to_csv(tmp / "xai" / f"a_s{sd}.csv", index=False)


def test_primitives():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    x, y = z + rng.normal(size=500) * 0.3, z + rng.normal(size=500) * 0.3
    assert stats.partial_corr(x, y, z)[0] < stats.partial_corr(x, y, np.zeros(500) + rng.normal(size=500))[0]


def test_full_synthetic(tmp_path):
    _triage(tmp_path)
    _xai(tmp_path)
    vd = stats.run_all(tmp_path)
    v = vd.set_index("hypothesis")["verdict"]
    assert v["H1a"] == "supported" and v["H1b"] == "supported" and v["H2"] == "supported"
    assert v["H3a"] == "supported"
    assert set(vd["hypothesis"]) == {"H1a", "H1b", "H2", "H3a", "H3b", "H3c"}
    assert (tmp_path / "tables" / "stats_anova.csv").exists()
    report.make_report(tmp_path)
    assert (tmp_path / "figures" / "workload_vs_severity.png").exists()
    assert (tmp_path / "tables" / "rq_traceability.csv").exists()


def test_degrades_single_seed_no_xai(tmp_path):
    _triage(tmp_path, backbones=("a",), seeds=(0,))
    vd = stats.run_all(tmp_path)
    assert (vd["verdict"] == "inconclusive").sum() >= 4
    report.make_report(tmp_path)


def test_empty_dir(tmp_path):
    vd = stats.run_all(tmp_path)
    assert (vd["verdict"] == "inconclusive").all()
    report.make_report(tmp_path)

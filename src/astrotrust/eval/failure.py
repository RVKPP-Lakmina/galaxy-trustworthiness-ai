"""Failure-detection scores and metrics (see CONTRACT.md). Higher score = more confident / accept."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

SCORES = ["msp", "neg_energy", "mcd_msp", "neg_mcd_entropy"]
BASELINES = ["softmax_thr0.8", "mcd_entropy"]
ALL_SCORES = SCORES + BASELINES
SOFTMAX_THRESHOLD = 0.8


def compute_scores(logits, mc_probs=None):
    """Return dict of (N,) float64 scores. mc_probs: (T,N,C). MC scores omitted if mc_probs is None."""
    logits = np.asarray(logits, dtype=np.float64)
    out = {
        "msp": softmax(logits, axis=1).max(1),
        "neg_energy": logsumexp(logits, axis=1),  # = -E(x), higher = more confident
    }
    out["softmax_thr0.8"] = out["msp"]  # same ranking; fixed tau=0.8 applied in triage
    if mc_probs is not None:
        m = np.asarray(mc_probs, dtype=np.float64).mean(0)
        out["mcd_msp"] = m.max(1)
        ent = -(m * np.log(np.clip(m, 1e-12, None))).sum(1)
        out["neg_mcd_entropy"] = -ent
        out["mcd_entropy"] = -ent  # Walmsley+2020 baseline: predictive entropy of the MC mean
    return out


def auroc_f(score, correct) -> float:
    """AUROC for failure detection: errors are positives, detector = -score."""
    pos = ~np.asarray(correct, bool)
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(-np.asarray(score, float))  # average ranks handle ties
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fpr95(score, correct) -> float:
    """FPR (correct predictions flagged as failures) at the threshold catching 95% of errors."""
    score = np.asarray(score, float)
    err = ~np.asarray(correct, bool)
    if err.sum() == 0 or (~err).sum() == 0:
        return float("nan")
    t = np.quantile(score[err], 0.95, method="higher")  # flag if score <= t
    return float((score[~err] <= t).mean())

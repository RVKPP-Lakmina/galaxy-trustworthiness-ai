import numpy as np


def softmax(logits):
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def accuracy(y, pred):
    return float((np.asarray(y) == np.asarray(pred)).mean())


def macro_f1(y, pred, classes=10):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, average="macro", labels=list(range(classes)), zero_division=0))


def reliability_data(probs, y, n_bins=15):
    """dict(bin_edges, acc, conf, count) over max-prob confidence bins."""
    conf = probs.max(-1)
    correct = (probs.argmax(-1) == np.asarray(y)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    acc = np.full(n_bins, np.nan)
    cf = np.full(n_bins, np.nan)
    cnt = np.zeros(n_bins, int)
    for i in range(n_bins):
        m = b == i
        cnt[i] = m.sum()
        if cnt[i]:
            acc[i] = correct[m].mean()
            cf[i] = conf[m].mean()
    return {"bin_edges": edges, "acc": acc, "conf": cf, "count": cnt}


def ece(probs, y, n_bins=15):
    r = reliability_data(probs, y, n_bins)
    ok = r["count"] > 0
    return float((r["count"][ok] / r["count"].sum() * np.abs(r["acc"][ok] - r["conf"][ok])).sum())

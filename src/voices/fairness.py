"""Group fairness metrics for a multi-class router where the group is the language."""
from __future__ import annotations

import numpy as np


def group_accuracy(y, p, g) -> dict:
    y, p, g = map(np.asarray, (y, p, g))
    return {str(k): float((y[g == k] == p[g == k]).mean()) for k in np.unique(g)}


def accuracy_gap(y, p, g) -> float:
    """Accuracy parity difference: best language minus worst language."""
    a = group_accuracy(y, p, g)
    return max(a.values()) - min(a.values())


def worst_group_accuracy(y, p, g) -> float:
    return min(group_accuracy(y, p, g).values())


def equal_opportunity_gap(y, p, g) -> float:
    """Multi-class equal opportunity: for every topic, the gap between the best and the
    worst language in recall (TPR) for that topic; averaged over topics."""
    y, p, g = map(np.asarray, (y, p, g))
    gaps = []
    for c in np.unique(y):
        rec = [((p[(y == c) & (g == k)]) == c).mean() for k in np.unique(g) if ((y == c) & (g == k)).any()]
        if len(rec) > 1:
            gaps.append(max(rec) - min(rec))
    return float(np.mean(gaps)) if gaps else 0.0


def paired_row_index(ids: np.ndarray) -> np.ndarray:
    """Matrix (n_ids x n_langs) of row positions so that a bootstrap can resample
    *utterance ids* (keeping all translations of one id together)."""
    ids = np.asarray(ids)
    uniq, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    if not (counts == counts[0]).all():
        raise ValueError("not a parallel sample")
    return order.reshape(len(uniq), counts[0])


def paired_bootstrap(metric, y, p, g, ids, n_boot=1000, seed=0) -> dict:
    idx = paired_row_index(ids)
    rng = np.random.default_rng(seed)
    y, p, g = map(np.asarray, (y, p, g))
    point = metric(y, p, g)
    vals = []
    for _ in range(n_boot):
        rows = idx[rng.integers(0, len(idx), len(idx))].ravel()
        vals.append(metric(y[rows], p[rows], g[rows]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"value": float(point), "ci_low": float(lo), "ci_high": float(hi)}

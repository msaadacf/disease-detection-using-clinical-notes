"""Evaluation metrics: AUC, sensitivity/specificity, per-race AUC, ES-AUC, ECE,
bootstrap confidence intervals and the DeLong test for paired AUCs."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .data import RACES


def youden_threshold(y, p) -> float:
    """Threshold maximising Youden's J = sensitivity + specificity - 1 (chosen on validation)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def sens_spec(y, p, thr):
    y, pred = np.asarray(y), np.asarray(p) >= thr
    tp, fn = np.sum(pred & (y == 1)), np.sum(~pred & (y == 1))
    tn, fp = np.sum(~pred & (y == 0)), np.sum(pred & (y == 0))
    return tp / max(tp + fn, 1), tn / max(tn + fp, 1)


def ece(y, p, n_bins=10) -> float:
    """Expected calibration error with equal-width probability bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


def es_auc(overall, group_aucs) -> float:
    """Equity-scaled AUC from FairCLIP (Luo et al., CVPR 2024): AUC / (1 + sum_g |AUC - AUC_g|)."""
    return overall / (1 + sum(abs(overall - g) for g in group_aucs))


def evaluate(y, p, race, thr) -> dict:
    y, p, race = np.asarray(y), np.asarray(p), np.asarray(race)
    auc = roc_auc_score(y, p)
    sens, spec = sens_spec(y, p, thr)
    out = {"auc": auc, "sensitivity": sens, "specificity": spec,
           "accuracy": float(np.mean((p >= thr) == y)),
           "auprc": average_precision_score(y, p), "ece": ece(y, p), "threshold": thr}
    g = []
    for r in RACES:
        m = race == r
        out[f"auc_{r}"] = roc_auc_score(y[m], p[m])
        g.append(out[f"auc_{r}"])
    out["es_auc"] = es_auc(auc, g)
    out["auc_gap"] = max(g) - min(g)
    return out


def bootstrap_ci(y, p, race, metric="auc", n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for an AUC-type metric ('auc', 'auc_<race>', 'es_auc')."""
    rng = np.random.default_rng(seed)
    y, p, race = np.asarray(y), np.asarray(p), np.asarray(race)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, pb, rb = y[idx], p[idx], race[idx]
        try:
            if metric == "auc":
                v = roc_auc_score(yb, pb)
            elif metric.startswith("auc_"):
                m = rb == metric[4:]
                v = roc_auc_score(yb[m], pb[m])
            elif metric == "es_auc":
                v = es_auc(roc_auc_score(yb, pb), [roc_auc_score(yb[rb == r], pb[rb == r]) for r in RACES])
            else:
                raise ValueError(metric)
        except ValueError:      # resample with one class only
            continue
        vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ---------- DeLong test (fast implementation, Sun & Xu 2014) ----------
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y, p1, p2):
    """Two-sided DeLong test for two correlated ROC AUCs. Returns (auc1, auc2, z, p_value)."""
    y = np.asarray(y)
    preds = np.vstack([p1, p2])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(z), float(2 * stats.norm.sf(abs(z)))

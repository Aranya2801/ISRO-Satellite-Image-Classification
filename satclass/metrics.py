"""Classification + calibration metrics. Kept dependency-free (numpy/torch only)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def confusion(y_true, y_pred, k):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def summarize(y_true, y_pred, k):
    """Overall accuracy, macro F1, Cohen's kappa, per-class P/R/F1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    n = cm.sum()
    po = tp.sum() / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return {
        "oa": float(po),
        "macro_f1": float(f1.mean()),
        "kappa": float((po - pe) / (1 - pe)),
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "f1": f1.tolist(),
        "confusion": cm.tolist(),
    }


def ece(probs: np.ndarray, y: np.ndarray, n_bins=15):
    """Expected calibration error with equal-width confidence bins."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            err += m.mean() * gap
            bins.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return float(err), bins


def nll(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float(F.cross_entropy(logits, y))


def fit_temperature(logits: torch.Tensor, y: torch.Tensor, iters=200) -> float:
    """Temperature scaling (Guo et al. 2017), fit on held-out val logits by NLL."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def mcnemar(y, pred_a, pred_b):
    """Exact two-sided McNemar test on paired predictions.

    Returns (b, c, p) where b = A right & B wrong, c = A wrong & B right.
    This is the right test for "is model A better than model B on the same
    test set" - it doesn't need multiple seeds.
    """
    from math import comb
    y, pa, pb = map(np.asarray, (y, pred_a, pred_b))
    a_ok, b_ok = pa == y, pb == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    n, k = b + c, min(b, c)
    if n == 0:
        return b, c, 1.0
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, float(min(1.0, p))

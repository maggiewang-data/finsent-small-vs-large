"""Evaluation metrics, written out by hand so every number is explainable.

- macro-F1: average F1 over the three classes, so the large "neutral" class
  can't hide poor performance on "negative".
- ECE (expected calibration error): when a model says it is 80% sure, is it
  right 80% of the time? Matters in regulated settings, where a confidence
  score decides whether a human reviews the output.
- Bootstrap CIs: the test set is a few hundred sentences, so a 1-point gap
  between models may be noise. Resampling tells us how much.
"""
from __future__ import annotations

import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def confusion(y_true, y_pred, n_classes: int = 3) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    m = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def per_class_f1(y_true, y_pred, n_classes: int = 3) -> list[float]:
    m = confusion(y_true, y_pred, n_classes)
    f1s = []
    for c in range(n_classes):
        tp = m[c, c]
        fp = m[:, c].sum() - tp
        fn = m[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(float(2 * tp / denom) if denom else 0.0)
    return f1s


def macro_f1(y_true, y_pred, n_classes: int = 3) -> float:
    return float(np.mean(per_class_f1(y_true, y_pred, n_classes)))


def ece(confidences, correct, n_bins: int = 10) -> float:
    """Bin predictions by confidence; ECE is the size-weighted average gap
    between each bin's mean confidence and its accuracy."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs(conf[mask].mean() - corr[mask].mean())
    return float(total)


def reliability_bins(confidences, correct, n_bins: int = 10):
    """(mean confidence, accuracy, count) per bin, for the reliability plot."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            rows.append((float(conf[mask].mean()), float(corr[mask].mean()), int(mask.sum())))
    return rows


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap: resample test sentences with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = [metric(y_true[idx], y_pred[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap_diff(y_true, pred_a, pred_b, metric, n_boot: int = 2000, seed: int = 0):
    """Is model A really better than model B on THIS test set?
    Resample the same indices for both models, so the comparison is paired.
    Returns (observed diff A-B, 95% CI low, high, share of resamples where A<=B)."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx]))
    diffs = np.asarray(diffs)
    observed = metric(y_true, pred_a) - metric(y_true, pred_b)
    return float(observed), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)), float((diffs <= 0).mean())


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max(axis=1, keepdims=True)  # subtract max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, y_true, temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), np.asarray(y_true)] + 1e-12)))


def fit_temperature(val_logits, val_labels, grid=None) -> float:
    """Temperature scaling (Guo et al., 2017): divide logits by one scalar T,
    chosen to minimize negative log-likelihood on the VALIDATION set.
    T > 1 softens over-confident predictions. It never changes which class
    wins, so accuracy is unchanged; only the confidence moves."""
    grid = np.linspace(0.5, 5.0, 91) if grid is None else grid
    return float(min(grid, key=lambda t: nll(val_logits, val_labels, t)))

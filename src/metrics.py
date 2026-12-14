"""Metrics and bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def evaluate(y_true, y_prob):
    """ROC-AUC and PR-AUC (average precision)."""
    return {"roc_auc": roc_auc_score(y_true, y_prob), "pr_auc": average_precision_score(y_true, y_prob)}


def bootstrap_ci(y_true, y_prob, metric, n=1000, seed=42):
    """95% bootstrap interval of metric(y_true, y_prob), by plain resampling of molecules."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        rows = rng.integers(0, len(y_true), len(y_true))
        if y_true[rows].min() == y_true[rows].max():  # one class only, metric undefined
            continue
        scores.append(metric(y_true[rows], y_prob[rows]))
    return tuple(np.percentile(scores, [2.5, 97.5]))


def nll(y_true, y_prob):
    """Negative log-likelihood (log loss)."""
    return log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7), labels=[0, 1])


def brier(y_true, y_prob):
    """Brier score: mean squared error of the probability."""
    return brier_score_loss(y_true, y_prob)


def paired_bootstrap_diff(y_true, prob_a, prob_b, metric, n=1000, seed=42):
    """metric(a) - metric(b). Returns (difference, low, high), 95% interval from paired resampling:
    both models are scored on the same resampled molecules."""
    y_true, prob_a, prob_b = np.asarray(y_true), np.asarray(prob_a), np.asarray(prob_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        rows = rng.integers(0, len(y_true), len(y_true))
        if y_true[rows].min() == y_true[rows].max():
            continue
        diffs.append(metric(y_true[rows], prob_a[rows]) - metric(y_true[rows], prob_b[rows]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return metric(y_true, prob_a) - metric(y_true, prob_b), low, high

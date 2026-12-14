"""Uncertainty helpers: ensembles, MC dropout, entropy decomposition, calibration, risk-coverage, similarity."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from src.train import device_of, predict_proba


def predict_members(models, graphs):
    """Probabilities of each model (eval mode), array [M, N] in the order of the graphs."""
    loader = DataLoader(graphs, batch_size=256, num_workers=0)
    return np.array([predict_proba(m, loader, hetero=False)[2] for m in models])


@torch.no_grad()
def mc_dropout_predict(model, graphs, T=30, seed=0):
    """T stochastic passes with dropout on and BatchNorm in eval mode. Array [T, N]."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    torch.manual_seed(seed)
    loader, device = DataLoader(graphs, batch_size=256, num_workers=0), device_of(model)
    passes = [torch.cat([torch.sigmoid(model(b.to(device)).squeeze(-1)).cpu() for b in loader]).numpy() for _ in range(T)]
    model.eval()
    return np.array(passes)


def entropy(p):
    """Binary entropy (natural log)."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def decompose(P):
    """P [M, N] -> (total, aleatoric, epistemic). total = entropy of the mean, aleatoric = mean entropy, epistemic = difference."""
    total, aleatoric = entropy(P.mean(axis=0)), entropy(P).mean(axis=0)
    return total, aleatoric, total - aleatoric


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return sum(len(b) / len(y) * abs(y[b].mean() - p[b].mean()) for b in bins)


def wrong_prediction(y, p):
    return ((p >= 0.5) != (y == 1)).astype(int)


def risk_coverage(y, p, score):
    """Keep the least uncertain molecules first. Returns (coverage, error rate among kept molecules)."""
    wrong = wrong_prediction(y, p)[np.argsort(score, kind="stable")]
    kept = np.arange(1, len(y) + 1)
    return kept / len(y), np.cumsum(wrong) / kept


def aurc(y, p, score):
    """Area under the risk-coverage curve (lower is better)."""
    coverage, risk = risk_coverage(y, p, score)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapezoid needs numpy 2; the environment is pinned to 1.26
    return trapezoid(risk, coverage)


def error_detection_auroc(y, p, score):
    """ROC-AUC of an uncertainty score for finding wrong predictions (threshold 0.5)."""
    return roc_auc_score(wrong_prediction(y, p), score)


def nearest_train_similarity(query_fps, train_fps):
    """Highest Tanimoto similarity of each query molecule to any train molecule (Morgan bit arrays)."""
    q, t = query_fps.astype("float32"), train_fps.astype("float32")
    inter = q @ t.T
    union = q.sum(1)[:, None] + t.sum(1)[None, :] - inter
    return (inter / np.maximum(union, 1)).max(axis=1)


def bootstrap_interval(statistic, n, seed, *arrays):
    """95% interval of statistic(*arrays) by resampling molecules (no class check, works for rates)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    values = []
    for _ in range(n):
        rows = rng.integers(0, len(arrays[0]), len(arrays[0]))
        values.append(statistic(*[a[rows] for a in arrays]))
    return tuple(np.percentile(values, [2.5, 97.5]))


def conformal_threshold(scores, alpha):
    """Finite-sample corrected quantile: the ceil((n+1)(1-alpha))-th smallest score (infinity if that rank is above n)."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if rank > n else np.sort(scores)[rank - 1]


def fit_conformal(p_cal, y_cal, alpha, class_conditional):
    """Thresholds [negative, positive]. Score = 1 - probability of the true class.
    Marginal: one threshold from all molecules (repeated twice). Class-conditional: one per true class."""
    scores = np.where(y_cal == 1, 1 - p_cal, p_cal)
    if not class_conditional:
        return np.full(2, conformal_threshold(scores, alpha))
    return np.array([conformal_threshold(scores[y_cal == c], alpha) for c in (0, 1)])


def predict_sets(p, thresholds):
    """Boolean [N, 2]: class c is in the set if 1 - p_c <= threshold of class c."""
    return np.column_stack([p <= thresholds[0], 1 - p <= thresholds[1]])


def set_summary(sets, y):
    """Coverage (overall and per class), mean set size, and the share of each kind of set."""
    y = y.astype(int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    return {"coverage": covered.mean(), "coverage_negative": covered[y == 0].mean(), "coverage_positive": covered[y == 1].mean(),
            "mean_size": size.mean(), "singleton_negative": (sets[:, 0] & (size == 1)).mean(),
            "singleton_positive": (sets[:, 1] & (size == 1)).mean(), "both": (size == 2).mean(), "empty": (size == 0).mean()}


def tercile_bins(values, n_bins=3):
    """Equal-count bins by rank, 0 = lowest values."""
    ranks = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return (ranks * n_bins // len(values)).astype(int)

"""Training and prediction for the GNN."""
import copy
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from src.metrics import evaluate, nll
from src.models import split_output


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_of(model):
    return next(model.parameters()).device


def bce_loss(output, y, hetero, pos_weight=None, n_samples=20):
    """Plain BCE with logits.

    Hetero: sample logits z_t = mu + sigma * eps, and return the NLL of the averaged probability,
    -log( mean_t p_t(true label) ), averaged over molecules. (Averaging the loss itself would
    always push sigma to 0, because BCE is convex in the logit.)
    """
    weight = None if pos_weight is None else torch.tensor(pos_weight, device=y.device)
    if not hetero:
        return F.binary_cross_entropy_with_logits(output.squeeze(-1), y, pos_weight=weight)
    mu, sigma = split_output(output)
    logits = mu + sigma * torch.randn(n_samples, len(mu), device=mu.device)
    log_p = -F.binary_cross_entropy_with_logits(logits, y.expand(n_samples, -1), pos_weight=weight, reduction="none")
    return -(torch.logsumexp(log_p, dim=0) - math.log(n_samples)).mean()


@torch.no_grad()
def predict_proba(model, loader, hetero, n_samples=100):
    """Eval mode. Returns mol_ids, y_true, y_prob, sigma (sigma is None unless hetero)."""
    model.eval()
    device = device_of(model)
    generator = torch.Generator(device=device).manual_seed(0)  # same samples every call
    ids, ys, probs, sigmas = [], [], [], []
    for batch in loader:
        batch = batch.to(device)
        output = model(batch)
        if hetero:
            mu, sigma = split_output(output)
            eps = torch.randn(n_samples, len(mu), device=device, generator=generator)
            prob = torch.sigmoid(mu + sigma * eps).mean(dim=0)
            sigmas.append(sigma.cpu())
        else:
            prob = torch.sigmoid(output.squeeze(-1))
        ids += list(batch.mol_id)
        ys.append(batch.y.cpu())
        probs.append(prob.cpu())
    sigma = torch.cat(sigmas).numpy() if hetero else None
    return ids, torch.cat(ys).numpy(), torch.cat(probs).numpy(), sigma


def train_one_epoch(model, loader, optimizer, hetero, pos_weight):
    model.train()
    device = device_of(model)
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = bce_loss(model(batch), batch.y, hetero, pos_weight)
        loss.backward()
        optimizer.step()
        total += loss.item() * batch.num_graphs
        count += batch.num_graphs
    return total / count


def fit(model, train_graphs, val_graphs, lr=1e-3, weight_decay=1e-5, batch_size=64, max_epochs=100,
        patience=15, seed=42, hetero=False, pos_weight=None, stop_metric="nll"):
    """AdamW with early stopping on val NLL (lower is better) or val ROC-AUC (higher is better).
    Returns (model with best weights, history table). The history records both metrics."""
    set_seed(seed)
    loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_loader = DataLoader(val_graphs, batch_size=256, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history, best_score, best_state, since_best = [], -np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, loader, optimizer, hetero, pos_weight)
        _, y, prob, _ = predict_proba(model, val_loader, hetero)
        scores = evaluate(y, prob)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": nll(y, prob),
                        "val_roc_auc": scores["roc_auc"], "val_pr_auc": scores["pr_auc"],
                        "seconds": time.time() - start})
        score = scores["roc_auc"] if stop_metric == "roc_auc" else -history[-1]["val_loss"]  # higher is better
        if score > best_score:
            best_score, best_state, since_best = score, copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)

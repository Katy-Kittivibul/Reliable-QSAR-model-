# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: notebooks//ipynb,stages//py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
# ---

# %% [markdown]
# # Stage 6D: Hybrid (GNN embedding + descriptors)
# GNN settings are fixed from 6C (hidden 64, depth 5, dropout 0.4, lr 0.00049). Only fusion (concat or gated) and branch
# dropout (0, 0.1, 0.2) are tested: 6 settings, 2 seeds each, objective = mean val NLL. The simplest setting within 0.005 NLL
# of the best is chosen (concat before gated, then lower branch dropout). The rules were fixed before any result.
# Validation only, no test set.

# %%
import sys
import time
from pathlib import Path

print("Python:", sys.executable)

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.metrics import bootstrap_ci, brier, evaluate, nll, paired_bootstrap_diff
from src.models import Hybrid
from src.train import fit, predict_proba, set_seed, train_one_epoch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

train_graphs = torch.load(config.graphs_path("train"), weights_only=False)
val_graphs = torch.load(config.graphs_path("val"), weights_only=False)
val_loader = DataLoader(val_graphs, batch_size=256, num_workers=0)
node_dim, edge_dim = train_graphs[0].x.shape[1], train_graphs[0].edge_attr.shape[1]
desc_dim = train_graphs[0].desc.shape[1]
val_ids = [g.mol_id for g in val_graphs]
y_val = np.array([float(g.y) for g in val_graphs])
print(f"train {len(train_graphs)}, val {len(val_graphs)} ({int(y_val.sum())} positives), descriptors {desc_dim}")

METRICS = {"ROC-AUC": roc_auc_score, "PR-AUC": average_precision_score, "NLL": nll, "Brier": brier}


def with_interval(prob, metric):
    low, high = bootstrap_ci(y_val, prob, metric, config.N_BOOTSTRAP, config.SEED)
    return f"{metric(y_val, prob):.3f} ({low:.3f} to {high:.3f})"


def interval_table(models):
    return pd.DataFrame({name: {m: with_interval(p, f) for m, f in METRICS.items()} for name, p in models.items()}).T


def val_probs(path):
    """Saved val predictions, in the order of the val graphs."""
    pred = pd.read_csv(path).set_index("mol_id").loc[val_ids]
    assert (pred["y_true"].to_numpy() == y_val).all(), "labels must match"
    return pred["y_prob"].to_numpy()

# %% [markdown]
# ## 1. Baseline fix: logistic regression without class weights
# The old baseline used `class_weight="balanced"`, which pushes probabilities up and inflates NLL and Brier.
# Same C=0.1, fitted on train only. Saved next to the old baseline (which stays unchanged).

# %%
scaled = pd.read_csv(config.DESCRIPTORS_SCALED_CSV)
labels = pd.read_csv(config.TARGET_CSV)[["mol_id", "label"]]
data = scaled[scaled["split"].isin(["train", "val"])].merge(labels, on="mol_id", how="left")
assert data["label"].notna().all()
features = [c for c in scaled.columns if c not in ("mol_id", "split")]
train_df, val_df = data[data["split"] == "train"], data[data["split"] == "val"].set_index("mol_id").loc[val_ids]
assert (val_df["label"].to_numpy() == y_val).all()

lr_model = LogisticRegression(C=0.1, max_iter=2000, random_state=config.SEED).fit(train_df[features], train_df["label"])
p_lr = lr_model.predict_proba(val_df[features])[:, 1]
pd.DataFrame({"mol_id": val_ids, "y_true": y_val, "y_prob": p_lr}).to_csv(config.VAL_PRED_BASELINE_UNWEIGHTED, index=False)
p_lr_weighted = val_probs(config.VAL_PRED_BASELINE)
print(interval_table({"logistic regression, unweighted": p_lr, "logistic regression, weighted (old baseline)": p_lr_weighted}).to_string())

# %% [markdown]
# ## 2. Smoke test
# Forward pass of both fusions, then a 32-molecule overfit test (no dropout, loss must fall below 0.05).

# %%
def build_hybrid(fusion, branch_dropout, dropout=None):
    s = config.GNN_CHOSEN
    return Hybrid(node_dim, edge_dim, desc_dim, hidden=s["hidden"], depth=s["depth"],
                  dropout=s["dropout"] if dropout is None else dropout, desc_hidden=config.HYBRID_DESC_HIDDEN,
                  fusion=fusion, branch_dropout=branch_dropout).to(device)


tiny = [g for g in train_graphs if float(g.y) == 1][:16] + [g for g in train_graphs if float(g.y) == 0][:16]
tiny_loader = DataLoader(tiny, batch_size=32, shuffle=True)
for fusion in config.HYBRID_FUSIONS:
    set_seed(0)
    model = build_hybrid(fusion, branch_dropout=0.0, dropout=0.0)
    batch = next(iter(val_loader)).to(device)
    assert model(batch).shape == (len(batch.y), 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for epoch in range(1, 501):
        loss = train_one_epoch(model, tiny_loader, optimizer, hetero=False, pos_weight=None)
        if loss < 0.05:
            break
    print(f"{fusion}: output shape OK, overfit loss {loss:.4f} after {epoch} epochs")
    assert loss < 0.05, "model cannot overfit 32 molecules"

# %% [markdown]
# ## 3. Search: fusion x branch dropout, 2 seeds each
# Training as in 6C: stop on val NLL, patience 10, max 80 epochs, batch size 64, lr 0.00049.

# %%
def settings_text(fusion, branch_dropout):
    return f"fusion={fusion},branch_dropout={branch_dropout}"


def n_parameters(fusion, branch_dropout):
    return sum(p.numel() for p in build_hybrid(fusion, branch_dropout).parameters())


def train_model(fusion, branch_dropout, seed):
    """Train one hybrid (stop on val NLL). Returns the model with its best weights and the history."""
    set_seed(seed)
    model = build_hybrid(fusion, branch_dropout)
    return fit(model, train_graphs, val_graphs, lr=config.GNN_CHOSEN["lr"], seed=seed, hetero=False,
               stop_metric="nll", **config.SEARCH_TRAIN)


def update_trials_csv(stage, rows):
    """Replace the rows of this stage in reports/trials.csv (so re-runs never duplicate)."""
    trials = pd.read_csv(config.TRIALS_CSV)
    trials = trials[trials["stage"] != stage]
    pd.concat([trials, pd.DataFrame(rows)], ignore_index=True).to_csv(config.TRIALS_CSV, index=False)


def run_setting(fusion, branch_dropout):
    start, rows = time.time(), []
    for seed in config.SEARCH_SEEDS:
        _, history = train_model(fusion, branch_dropout, seed)
        rows.append(history.loc[history["val_loss"].idxmin()])  # best epoch by NLL
    best = pd.DataFrame(rows)
    return {"fusion": fusion, "branch_dropout": branch_dropout, "n_params": n_parameters(fusion, branch_dropout),
            "val_nll": best["val_loss"].mean(), "val_roc_auc": best["val_roc_auc"].mean(),
            "val_pr_auc": best["val_pr_auc"].mean(), "seconds": time.time() - start}


search = []
for fusion in config.HYBRID_FUSIONS:
    for branch_dropout in config.HYBRID_BRANCH_DROPOUTS:
        search.append(run_setting(fusion, branch_dropout))
        print(f"{settings_text(fusion, branch_dropout)}: NLL {search[-1]['val_nll']:.4f} ({search[-1]['seconds']:.0f}s)", flush=True)

table = pd.DataFrame(search).sort_values("val_nll").reset_index(drop=True)
print(table.round(4).to_string())
update_trials_csv("6D", [{"stage": "6D", "model": "hybrid", "setting": settings_text(r["fusion"], r["branch_dropout"]),
                          "seed": "+".join(map(str, config.SEARCH_SEEDS)), "val_roc_auc": r["val_roc_auc"],
                          "val_pr_auc": r["val_pr_auc"], "val_nll": r["val_nll"], "n_params": r["n_params"],
                          "seconds": r["seconds"]} for r in table.to_dict("records")])

# %% [markdown]
# ### Decision (simplicity rule)

# %%
def choose_setting(table):
    """Within the margin of the best NLL, take concat before gated, then the lower branch dropout."""
    best_nll = table["val_nll"].min()
    close = table[table["val_nll"] <= best_nll + config.SIMPLICITY_MARGIN].copy()
    close["order"] = close["fusion"].map(config.HYBRID_FUSIONS.index)
    return close.sort_values(["order", "branch_dropout"]).iloc[0], best_nll, len(close)


chosen, best_nll, n_close = choose_setting(table)
FUSION, BRANCH_DROPOUT = chosen["fusion"], float(chosen["branch_dropout"])
best = table.iloc[0]
print(f"The best setting is {settings_text(best['fusion'], best['branch_dropout'])} with NLL {best_nll:.4f}. "
      f"{n_close} setting(s) are within {config.SIMPLICITY_MARGIN} of it. By the simplicity order the chosen one is "
      f"{settings_text(FUSION, BRANCH_DROPOUT)} (NLL {chosen['val_nll']:.4f}).")

# %% [markdown]
# ## 4. Final models: chosen setting, seeds 0 to 4
# Weights and validation predictions are saved per seed. The ensemble averages the 5 predictions.

# %%
config.MODELS_DIR.mkdir(exist_ok=True)
final_models, runs = [], []
for seed in config.FINAL_SEEDS:
    model, history = train_model(FUSION, BRANCH_DROPOUT, seed)
    ids, y, prob, _ = predict_proba(model, val_loader, hetero=False)
    assert ids == val_ids
    torch.save(model.state_dict(), str(config.HYBRID_WEIGHTS).format(seed=seed))
    pd.DataFrame({"mol_id": ids, "y_true": y, "y_prob": prob}).to_csv(str(config.HYBRID_PRED).format(seed=seed), index=False)
    scores = evaluate(y, prob)
    runs.append({"seed": seed, "best_epoch": int(history.loc[history["val_loss"].idxmin(), "epoch"]),
                 "val_roc_auc": scores["roc_auc"], "val_pr_auc": scores["pr_auc"], "val_nll": nll(y, prob),
                 "val_brier": brier(y, prob), "prob": prob})
    final_models.append(model)
    print(f"seed {seed}: ROC-AUC {scores['roc_auc']:.3f} NLL {runs[-1]['val_nll']:.3f}", flush=True)

METRIC_COLUMNS = ["val_roc_auc", "val_pr_auc", "val_nll", "val_brier"]
per_seed = pd.DataFrame(runs)[["seed", "best_epoch"] + METRIC_COLUMNS]
print(per_seed.round(3).to_string(index=False))
print("\nMean +/- std over 5 seeds")
print(pd.Series({m: f"{per_seed[m].mean():.3f} +/- {per_seed[m].std():.3f}" for m in METRIC_COLUMNS}).to_string())
p_hybrid = np.mean([r["prob"] for r in runs], axis=0)
update_trials_csv("6D-final", [{"stage": "6D-final", "model": "hybrid", "setting": settings_text(FUSION, BRANCH_DROPOUT),
                                "seed": r["seed"], "val_roc_auc": r["val_roc_auc"], "val_pr_auc": r["val_pr_auc"],
                                "val_nll": r["val_nll"], "n_params": n_parameters(FUSION, BRANCH_DROPOUT)} for r in runs])

# %% [markdown]
# ## 5. Comparison with 95% bootstrap intervals
# The GNN ensemble is the 5-seed plain ensemble from 6C (files are read, not retrained).

# %%
p_gnn = np.mean([val_probs(str(config.GNN_FINAL_PLAIN_PRED).format(seed=s)) for s in config.FINAL_SEEDS], axis=0)
MODELS = {"logistic regression, unweighted": p_lr, "logistic regression, weighted (old baseline)": p_lr_weighted,
          "GNN, 5-seed plain ensemble": p_gnn, "hybrid, 5-seed ensemble": p_hybrid}
print(interval_table(MODELS).to_string())

# %% [markdown]
# ## 6. Paired bootstrap of differences
# Same resampled molecules for both models, 1000 resamples. For ROC-AUC and PR-AUC higher is better, for NLL lower is better.

# %%
def verdict(low, high, higher_is_better):
    """Plain sentence for the first model of a paired comparison."""
    if low > 0 or high < 0:
        return "first model is better" if (low > 0) == higher_is_better else "first model is worse"
    return "no clear difference"


def compare(a_name, a_prob, b_name, b_prob):
    print(f"\n{a_name} minus {b_name}")
    for name, metric, higher in [("ROC-AUC", roc_auc_score, True), ("PR-AUC", average_precision_score, True), ("NLL", nll, False)]:
        diff, low, high = paired_bootstrap_diff(y_val, a_prob, b_prob, metric, config.N_BOOTSTRAP, config.SEED)
        print(f"  {name}: {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f}) -> {verdict(low, high, higher)}")


compare("hybrid ensemble", p_hybrid, "GNN ensemble", p_gnn)
compare("hybrid ensemble", p_hybrid, "unweighted LR", p_lr)
compare("GNN ensemble", p_gnn, "unweighted LR", p_lr)

# %% [markdown]
# ## 7. Branch reliance (hybrid ensemble, validation only)
# At prediction time one branch is set to zero. If the score barely moves, the model does not use that branch.

# %%
def ensemble_with_zeroed(branch):
    probs = []
    for model in final_models:
        model.zero = branch
        probs.append(predict_proba(model, val_loader, hetero=False)[2])
        model.zero = None
    return np.mean(probs, axis=0)


reliance = {"both branches (normal)": p_hybrid, "graph branch zeroed": ensemble_with_zeroed("graph"),
            "descriptor branch zeroed": ensemble_with_zeroed("desc")}
print(interval_table(reliance).to_string())

if FUSION == "gated":
    gates = np.array([np.concatenate([m.gate_mean(b.to(device)).cpu().numpy() for b in val_loader]) for m in final_models])
    print(f"\nGate (1 = graph, 0 = descriptors): mean {gates.mean():.3f}; spread over molecules (std) {gates.mean(0).std():.3f}; "
          f"spread over seeds of the mean gate (std) {gates.mean(1).std():.3f}")
else:
    print("\nConcat fusion was chosen, so there is no gate to report.")

# %% [markdown]
# ## 8. Disagreement check (validation only)
# d = |p_GNN ensemble - p_unweighted LR|. Does d find the hybrid ensemble's wrong predictions (threshold 0.5)? Compared with
# the ordinary uncertainty 0.5 - |p - 0.5| of the hybrid ensemble.

# %%
wrong = ((p_hybrid >= 0.5) != (y_val == 1)).astype(int)
d = np.abs(p_gnn - p_lr)
uncertainty = 0.5 - np.abs(p_hybrid - 0.5)
print(f"Wrong hybrid predictions: {wrong.sum()} of {len(wrong)}")
for name, score in [("disagreement d", d), ("uncertainty 0.5 - |p - 0.5|", uncertainty)]:
    low, high = bootstrap_ci(wrong, score, roc_auc_score, config.N_BOOTSTRAP, config.SEED)
    print(f"ROC-AUC of {name} for detecting wrong predictions: {roc_auc_score(wrong, score):.3f} ({low:.3f} to {high:.3f})")
rho = spearmanr(d, uncertainty).correlation
diff, low, high = paired_bootstrap_diff(wrong, d, uncertainty, roc_auc_score, config.N_BOOTSTRAP, config.SEED)
print(f"Spearman correlation between d and uncertainty: {rho:.2f}")
print(f"ROC-AUC of d minus ROC-AUC of uncertainty: {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f})")

# %% [markdown]
# ## Findings
# - **Baseline fix.** The unweighted logistic regression has val NLL 0.249 (0.200 to 0.304) and Brier 0.075, against 0.374 and
#   0.119 for the old weighted baseline. ROC-AUC is the same (0.892). So the NLL gap seen in 6C was class weighting, not a better
#   model: the unweighted baseline and the GNN ensemble are equally well calibrated (paired NLL difference -0.004, 95% -0.028 to +0.021).
#   The 6C statement "GNN has better calibrated probabilities than the baseline" is replaced by this one.
# - **Search.** All 6 settings fall within 0.2303 to 0.2340 mean val NLL, far inside the seed noise of about 0.005. By the rule
#   (fixed beforehand) the simplest was chosen: concat fusion, branch dropout 0 (99,521 parameters, search NLL 0.2326). Gated fusion and
#   branch dropout gave no measurable gain.
# - **Hybrid, 5 seeds.** ROC-AUC 0.905 +/- 0.003, PR-AUC 0.609 +/- 0.018, NLL 0.236 +/- 0.003, Brier 0.073 +/- 0.001. Training stops early
#   (best epochs 5 to 9): the descriptor branch fits quickly.
# - **Ensemble comparison.** Hybrid ensemble 0.908 ROC-AUC / 0.617 PR-AUC / 0.231 NLL; GNN ensemble 0.893 / 0.605 / 0.245;
#   unweighted LR 0.892 / 0.592 / 0.249. The hybrid is numerically ahead on every measure, but no paired interval excludes zero:
#   hybrid minus GNN ROC-AUC +0.015 (-0.008 to +0.038), NLL -0.013 (-0.035 to +0.008); hybrid minus unweighted LR ROC-AUC +0.016
#   (-0.002 to +0.038), NLL -0.018 (-0.040 to +0.001). **No clear difference between hybrid, GNN and logistic regression.** By the
#   section 3b rule (interval includes 0, choose the simpler model) the logistic regression and the GNN are not beaten.
# - **Branch reliance.** Zeroing the graph branch: ROC-AUC 0.908 to 0.888. Zeroing the descriptor branch: 0.908 to 0.874, and NLL
#   rises to 0.51. Both branches are used, the descriptor branch more. Caution: zeroing feeds the head an input it never saw in
#   training, so the NLL after zeroing mostly shows that shift, and these intervals are not paired, so the order of the two
#   drops is not claimed. The graph-free hybrid (0.888) is about the logistic regression (0.892).
# - **Disagreement check.** 64 of 618 hybrid predictions are wrong. The disagreement d = |p_GNN - p_LR| detects them with ROC-AUC 0.814
#   (0.772 to 0.856); the ordinary uncertainty 0.5 - |p - 0.5| gets 0.882 (0.848 to 0.915). The paired difference is -0.068
#   (-0.108 to -0.031): disagreement alone is clearly worse. The two are correlated (Spearman 0.79). So d carries a real error signal,
#   but this test does not show that it adds information beyond the probability itself; that would need a combined score, not done here.
# - **Bottom line.** The hybrid is the best model by point estimates, but with 77 validation positives this is not a supported
#   difference. Stage 7 can use either; the plan is to use the hybrid ensemble and the GNN ensemble side by side, and judge the
#   uncertainty methods on how well they separate good from bad predictions.

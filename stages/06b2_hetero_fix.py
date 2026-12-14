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
# # Stage 6B fix: heteroscedastic loss and early stopping
# The first hetero run averaged the cross-entropy over sampled logits. Cross-entropy is convex in the logit, so noise
# always raises that loss and sigma collapses to 0. The fix is the NLL of the Monte Carlo averaged probability.
# Early stopping also moves from val ROC-AUC to val NLL. Train and validation graphs only, no test set.

# %%
import sys
from pathlib import Path

print("Python:", sys.executable)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.metrics import brier, evaluate, nll, paired_bootstrap_diff
from src.models import GNN
from src.train import bce_loss, fit, predict_proba, set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

train_graphs = torch.load(config.graphs_path("train"), weights_only=False)
val_graphs = torch.load(config.graphs_path("val"), weights_only=False)
val_loader = DataLoader(val_graphs, batch_size=256, num_workers=0)
node_dim, edge_dim = train_graphs[0].x.shape[1], train_graphs[0].edge_attr.shape[1]
SEEDS = [0, 1, 2]

# %% [markdown]
# ## 1. Why the old loss collapsed sigma
# One confidently wrong example: logit +4, true label 0. Loss for different sigma, with many samples so the
# numbers are not noisy. OLD = average of the cross-entropy. NEW = NLL of the averaged probability (`bce_loss`).

# %%
def old_loss(mu, sigma, y, n_samples):
    """The previous hetero loss: average the cross-entropy over sampled logits."""
    logits = mu + sigma * torch.randn(n_samples, generator=torch.Generator().manual_seed(0))
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, y)).item()


def new_loss(mu, sigma, y, n_samples):
    output = torch.tensor([[mu, torch.tensor(sigma).expm1().log().item()]])  # raw sigma so softplus(raw) = sigma
    torch.manual_seed(0)
    return bce_loss(output, torch.tensor([y]), hetero=True, n_samples=n_samples).item()


demo = pd.DataFrame([{"sigma": s, "old loss": old_loss(4.0, s, 0.0, 200_000), "new loss": new_loss(4.0, s, 0.0, 200_000)}
                     for s in (0.01, 1.0, 3.0)])
print(demo.round(3).to_string(index=False))

old_rises = demo["old loss"].is_monotonic_increasing
new_falls = demo["new loss"].is_monotonic_decreasing
print("\nBehaves as expected (old rises with sigma, new falls):", old_rises and new_falls)
print("Plain meaning: with the old loss, noise on a wrong prediction only costs more, so sigma is pushed to 0."
      if old_rises else "Unexpected: the old loss did not rise with sigma.")
print("With the new loss, a wrong prediction is cheaper when sigma is large, so sigma can grow where the model is unsure."
      if new_falls else "Unexpected: the new loss did not fall with sigma.")

# %% [markdown]
# ## 2. Helpers
# One function runs a model for a seed. The seed is set before the model is built, so the start weights are reproducible too.

# %%
SETTING = "hidden=256,depth=3,dropout=0.1,lr=0.001"


def run_gnn(seed, hetero, stop_metric):
    """Train one GNN on train, score on val. Returns a dict with the metrics, predictions and history."""
    set_seed(seed)
    model = GNN(node_dim, edge_dim, hetero=hetero, **config.GNN_DEFAULTS).to(device)
    model, history = fit(model, train_graphs, val_graphs, seed=seed, hetero=hetero, stop_metric=stop_metric,
                         **config.TRAIN_DEFAULTS)
    ids, y, prob, sigma = predict_proba(model, val_loader, hetero)
    best = history["val_roc_auc"].idxmax() if stop_metric == "roc_auc" else history["val_loss"].idxmin()
    scores = evaluate(y, prob)
    return {"seed": seed, "stop_metric": stop_metric, "hetero": hetero, "epochs_run": len(history),
            "best_epoch": int(history.loc[best, "epoch"]), "val_roc_auc": scores["roc_auc"],
            "val_pr_auc": scores["pr_auc"], "val_nll": nll(y, prob), "val_brier": brier(y, prob),
            "ids": ids, "y": y, "prob": prob, "sigma": sigma}


TABLE_COLUMNS = ["seed", "best_epoch", "val_roc_auc", "val_pr_auc", "val_nll", "val_brier"]
METRIC_COLUMNS = ["val_roc_auc", "val_pr_auc", "val_nll", "val_brier"]


def show(runs, title):
    table = pd.DataFrame(runs)[TABLE_COLUMNS]
    print(title)
    print(table.round(3).to_string(index=False))
    print("mean", table[METRIC_COLUMNS].mean().round(3).to_dict())
    print("std ", table[METRIC_COLUMNS].std().round(3).to_dict())
    return table

# %% [markdown]
# ## 3. Plain GNN: early stopping on ROC-AUC versus NLL
# Seeds 0, 1, 2 for each stopping metric. Which one gives more stable results across seeds?

# %%
plain_runs = {stop: [run_gnn(seed, hetero=False, stop_metric=stop) for seed in SEEDS] for stop in ("roc_auc", "nll")}
plain_tables = {stop: show(runs, f"\nPlain GNN, stop on {stop}") for stop, runs in plain_runs.items()}

# %%
stds = {stop: t[METRIC_COLUMNS + ["best_epoch"]].std() for stop, t in plain_tables.items()}
compare = pd.DataFrame(stds)
print("Std across seeds:")
print(compare.round(3).to_string())
wins = (compare["nll"] < compare["roc_auc"]).sum()
print(f"\nStopping on NLL has the lower std on {wins} of {len(compare)} measures "
      f"-> {'NLL' if wins > len(compare) / 2 else 'ROC-AUC' if wins < len(compare) / 2 else 'neither clearly'} is more stable.")

# %% [markdown]
# ## 4. Heteroscedastic GNN with the new loss
# Stop on NLL, seeds 0, 1, 2.

# %%
hetero_runs = [run_gnn(seed, hetero=True, stop_metric="nll") for seed in SEEDS]
hetero_table = show(hetero_runs, "Hetero GNN (new loss), stop on nll")

# %% [markdown]
# ## 5. Does sigma tell us anything? (seed 0)
# "Wrong" means the predicted class (probability above 0.5) differs from the label. Two scores for spotting wrong predictions:
# sigma (higher = more uncertain), and the plain probability uncertainty -|p - 0.5| (closer to 0.5 = more uncertain).

# %%
run0 = hetero_runs[0]
y, p, sigma = run0["y"], run0["prob"], run0["sigma"]
wrong = ((p >= 0.5) != (y == 1)).astype(int)
prob_uncertainty = -np.abs(p - 0.5)

print("Sigma percentiles (5, 25, 50, 75, 95):", np.percentile(sigma, [5, 25, 50, 75, 95]).round(3))
print(f"Mean sigma, correct predictions: {sigma[wrong == 0].mean():.3f} (n={int((wrong == 0).sum())})")
print(f"Mean sigma, wrong predictions:   {sigma[wrong == 1].mean():.3f} (n={int(wrong.sum())})")
auc_sigma = roc_auc_score(wrong, sigma)
auc_prob = roc_auc_score(wrong, prob_uncertainty)
print(f"ROC-AUC for detecting wrong predictions: sigma {auc_sigma:.3f} | probability uncertainty {auc_prob:.3f}")
print(f"Spearman correlation between sigma and probability uncertainty: {spearmanr(sigma, prob_uncertainty)[0]:.2f}")

diff, low, high = paired_bootstrap_diff(wrong, sigma, prob_uncertainty, roc_auc_score, config.N_BOOTSTRAP, config.SEED)
print(f"Paired bootstrap, sigma minus probability uncertainty: {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f})")
if low > 0:
    print("Sigma detects wrong predictions better than the probability alone.")
elif high < 0:
    print("Sigma detects wrong predictions worse than the probability alone.")
else:
    print("Sigma adds nothing clear beyond the probability: the difference includes 0.")

# %% [markdown]
# ## 6. Save predictions and log the runs

# %%
old_file = config.VAL_PRED_GNN_HETERO
backup = config.REPORTS / "val_pred_gnn_hetero_v1.csv"
if not backup.exists():  # keep the first (old loss) version once
    old_file.rename(backup)
pd.DataFrame({"mol_id": run0["ids"], "y_true": y, "y_prob": p, "sigma": sigma}).to_csv(old_file, index=False)
print("Saved", old_file.name, "(old version kept as", backup.name + ")")


def trial_rows(runs):
    return [{"stage": "6B-fix", "model": "gnn_hetero_v2" if r["hetero"] else "gnn",
             "setting": f"{SETTING},stop={r['stop_metric']}", "seed": r["seed"], "val_roc_auc": r["val_roc_auc"],
             "val_pr_auc": r["val_pr_auc"], "val_nll": r["val_nll"]} for r in runs]


trials = pd.read_csv(config.TRIALS_CSV)
trials = trials[trials["stage"] != "6B-fix"]  # re-running does not duplicate rows
all_runs = plain_runs["roc_auc"] + plain_runs["nll"] + hetero_runs
pd.concat([trials, pd.DataFrame(trial_rows(all_runs))], ignore_index=True).to_csv(config.TRIALS_CSV, index=False)
print("trials.csv rows:", len(pd.read_csv(config.TRIALS_CSV)))

# %% [markdown]
# ## Findings
# Numbers below are from this notebook run, which the saved files and `reports/trials.csv` hold. An earlier run of the
# script (same seeds) gave slightly different numbers because GPU max pooling is not deterministic. Where the two runs
# disagree, it is said below.
#
# - **The loss fix behaves as intended.** For a confidently wrong example (logit +4, label 0) the old loss rises with sigma
#   (4.018, 4.026, 4.213) and the new loss falls (4.018, 3.567, 2.069). The old loss could only push sigma towards 0.
# - **Sigma no longer collapses, but it stays small.** Percentiles (5, 25, 50, 75, 95): 0.002, 0.005, 0.015, 0.050, 0.167.
#   Mean sigma is 0.092 for wrong predictions and 0.035 for correct ones (53 wrong, 565 correct).
# - **Sigma adds nothing beyond the probability.** For spotting wrong predictions, sigma gives ROC-AUC 0.820 and the plain
#   uncertainty -|p - 0.5| gives 0.825. The paired difference is -0.005 (-0.022 to +0.010), and the two scores are almost the
#   same ranking (Spearman 0.98). The first script run gave 0.852 vs 0.851 and 0.91, the same conclusion.
#   Do not present sigma as separate "aleatoric" information in Stage 7 unless it beats this reference.
# - **Stopping on NLL gives better and steadier probabilities.** Mean NLL 0.248 (std 0.005) against 0.267 (std 0.020) when
#   stopping on ROC-AUC, and Brier 0.075 against 0.079. In the first script run it was 0.247 against 0.278, with one
#   ROC-stopped seed at NLL 0.342. ROC-AUC is about the same (0.893 vs 0.897, within noise). The count of "more stable"
#   measures flipped between the two runs (2 of 5 in the first, 4 of 5 here), so only the NLL and Brier result is reliable.
#   With 3 seeds, the ROC-AUC and PR-AUC stds are not trustworthy.
# - **Hetero GNN (new loss, stop on NLL) is slightly better than the plain GNN on probabilities.** Mean over 3 seeds:
#   ROC-AUC 0.894, PR-AUC 0.641, NLL 0.243, Brier 0.070, against 0.893, 0.589, 0.248, 0.075 for the plain GNN stopped on NLL.
#   The same direction appeared in the first run (PR-AUC 0.640 against 0.598). It is not tested with a paired bootstrap yet, so no claim.
# - **Seed 0 of a same-seed rerun is not identical** (for example the ROC-stopped best epoch was 7 in the first run and 23 here).
#   Use several seeds and paired bootstraps for every comparison.

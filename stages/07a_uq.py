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
# # Stage 7A: Uncertainty on validation
# Primary model: hybrid concat ensemble (5 seeds). Methods: deep ensemble, MC dropout (seed 0), with unweighted logistic
# regression and the hetero GNN ensemble as references. Every uncertainty score is compared with the plain probability
# uncertainty 0.5 - |p - 0.5|. Validation only: no test graphs, no test predictions.

# %%
import sys
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.metrics import bootstrap_ci, brier, nll, paired_bootstrap_diff
from src.models import Hybrid
from src.uq import (aurc, bootstrap_interval, decompose, ece, error_detection_auroc, mc_dropout_predict,
                    nearest_train_similarity, predict_members, risk_coverage, wrong_prediction)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N, SEED = config.N_BOOTSTRAP, config.SEED

# %% [markdown]
# ## 1. Load the 5 hybrid models and rebuild the validation predictions
# The rebuilt predictions must match the files saved in 6D.

# %%
train_graphs = torch.load(config.graphs_path("train"), weights_only=False)
val_graphs = torch.load(config.graphs_path("val"), weights_only=False)
val_ids = [g.mol_id for g in val_graphs]
y = np.array([float(g.y) for g in val_graphs])
node_dim, edge_dim, desc_dim = train_graphs[0].x.shape[1], train_graphs[0].edge_attr.shape[1], train_graphs[0].desc.shape[1]


def load_hybrid(seed):
    s = config.GNN_CHOSEN
    model = Hybrid(node_dim, edge_dim, desc_dim, hidden=s["hidden"], depth=s["depth"], dropout=s["dropout"],
                   desc_hidden=config.HYBRID_DESC_HIDDEN, **config.HYBRID_CHOSEN).to(device)
    model.load_state_dict(torch.load(str(config.HYBRID_WEIGHTS).format(seed=seed), map_location=device))
    return model.eval()


def saved_probs(path):
    """Saved val predictions in the order of the val graphs, with a label check."""
    pred = pd.read_csv(path).set_index("mol_id").loc[val_ids]
    assert (pred["y_true"].to_numpy() == y).all(), "labels must match"
    return pred["y_prob"].to_numpy()


models = [load_hybrid(seed) for seed in config.FINAL_SEEDS]
P = predict_members(models, val_graphs)  # [5, N]
saved = np.array([saved_probs(str(config.HYBRID_PRED).format(seed=s)) for s in config.FINAL_SEEDS])
print(f"Rebuilt {P.shape[0]} members x {P.shape[1]} molecules. Largest difference from the saved files: {np.abs(P - saved).max():.2e}")
assert np.abs(P - saved).max() < 1e-4

# %% [markdown]
# ## 2. Deep ensemble
# Mean probability of the 5 members. total = entropy of the mean, aleatoric = mean of the members' entropies,
# epistemic = total - aleatoric (disagreement between members).

# %%
p_ens = P.mean(axis=0)
total, aleatoric, epistemic = decompose(P)
print(pd.DataFrame({"total": total, "aleatoric": aleatoric, "epistemic": epistemic}).describe().round(4).to_string())

# %% [markdown]
# ## 3. MC dropout (hybrid seed 0, 30 passes)
# Dropout stays on at prediction time, BatchNorm stays in eval mode. The same decomposition is applied across the passes.

# %%
P_mc = mc_dropout_predict(models[0], val_graphs, T=config.MC_PASSES, seed=SEED)  # [30, N]
p_mc = P_mc.mean(axis=0)
total_mc, aleatoric_mc, epistemic_mc = decompose(P_mc)
print(f"MC dropout: {P_mc.shape[0]} passes. Mean epistemic {epistemic_mc.mean():.4f} (ensemble: {epistemic.mean():.4f}). "
      f"Mean-of-passes ROC-AUC {roc_auc_score(y, p_mc):.3f}")

# %% [markdown]
# ## 4. Reference models (existing predictions, no new training)

# %%
p_lr = saved_probs(config.VAL_PRED_BASELINE_UNWEIGHTED)
hetero = np.array([saved_probs(str(config.GNN_FINAL_HETERO_PRED).format(seed=s)) for s in config.FINAL_SEEDS])
p_hetero = hetero.mean(axis=0)
sigma = np.array([pd.read_csv(str(config.GNN_FINAL_HETERO_PRED).format(seed=s)).set_index("mol_id").loc[val_ids, "sigma"]
                  for s in config.FINAL_SEEDS]).mean(axis=0)
print(f"Unweighted LR and {len(hetero)} hetero GNN seeds loaded. Mean hetero sigma {sigma.mean():.3f}")

# %% [markdown]
# ## 5. Metrics with 95% bootstrap intervals and reliability diagram

# %%
METRICS = {"ROC-AUC": roc_auc_score, "PR-AUC": average_precision_score, "NLL": nll, "Brier": brier, "ECE": ece}
MODELS = {"LR unweighted": p_lr, "hybrid seed 0": P[0], "hybrid deep ensemble": p_ens,
          "hybrid MC dropout": p_mc, "hetero GNN ensemble": p_hetero}


def with_interval(p, metric):
    low, high = bootstrap_ci(y, p, metric, N, SEED)
    return f"{metric(y, p):.3f} ({low:.3f} to {high:.3f})"


print(pd.DataFrame({name: {m: with_interval(p, f) for m, f in METRICS.items()} for name, p in MODELS.items()}).T.to_string())

# %%
def reliability_points(p, n_bins=10):
    bins = np.array_split(np.argsort(p), n_bins)
    return [p[b].mean() for b in bins], [y[b].mean() for b in bins]


fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="perfect")
for name, color in [("hybrid deep ensemble", "#4C78A8"), ("hybrid MC dropout", "#F58518"), ("LR unweighted", "#54A24B")]:
    ax.plot(*reliability_points(MODELS[name]), marker="o", color=color, label=name)
ax.set(xlabel="Mean predicted probability (10 equal-count bins)", ylabel="Observed share of actives",
       title="Reliability, validation")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
config.FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(config.FIGURES / "07a_reliability.png", dpi=150)
plt.show()

# %% [markdown]
# ## 6. Error detection (deep ensemble)
# A prediction is wrong if the ensemble probability is on the wrong side of 0.5. A higher score should mean more uncertain.
# (a) baseline 0.5 - |p - 0.5|; (b) total entropy; (c) epistemic alone; (d) combined: logistic regression on
# [total entropy, epistemic], 5-fold stratified cross-validation on val, out-of-fold predicted risk.

# %%
wrong = wrong_prediction(y, p_ens)
score_a = 0.5 - np.abs(p_ens - 0.5)
score_d = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), np.column_stack([total, epistemic]),
                            wrong, cv=StratifiedKFold(config.UQ_CV_FOLDS, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
SCORES = {"(a) 0.5 - |p - 0.5|": score_a, "(b) total entropy": total, "(c) epistemic alone": epistemic,
          "(d) combined (cross-validated)": score_d}
print(f"Wrong predictions: {wrong.sum()} of {len(wrong)}")
print(f"Total entropy ranks the molecules exactly like (a): Spearman {spearmanr(total, score_a).correlation:.3f}. "
      "It is the same score, only on a different scale.")


def auroc_text(score):
    low, high = bootstrap_ci(wrong, score, roc_auc_score, N, SEED)
    return f"{roc_auc_score(wrong, score):.3f} ({low:.3f} to {high:.3f})"


print(pd.Series({name: auroc_text(s) for name, s in SCORES.items()}, name="ROC-AUC for wrong predictions").to_string())
print(f"Spearman of epistemic with (a): {spearmanr(epistemic, score_a).correlation:.2f}")


# %%
def verdict_higher_is_better(low, high):
    return "better" if low > 0 else "worse" if high < 0 else "no clear difference"


for name, score in [("(d) combined", score_d), ("(c) epistemic alone", epistemic)]:
    diff, low, high = paired_bootstrap_diff(wrong, score, score_a, roc_auc_score, N, SEED)
    print(f"{name} minus (a): ROC-AUC {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f}) -> {verdict_higher_is_better(low, high)}")
low_d = paired_bootstrap_diff(wrong, score_d, score_a, roc_auc_score, N, SEED)[1]
low_c = paired_bootstrap_diff(wrong, epistemic, score_a, roc_auc_score, N, SEED)[1]
print("\nDoes the epistemic part add information beyond the probability?",
      "Yes, the combined score is clearly better than the probability alone." if low_d > 0 else
      "No clear evidence: the combined score is not clearly better than the probability alone.")

# %% [markdown]
# ## 7. Risk-coverage
# Keep the most confident molecules first. The table shows the error rate among the kept molecules.

# %%
RC_SCORES = {"(a) 0.5 - |p - 0.5|": score_a, "(c) epistemic alone": epistemic, "(d) combined": score_d}
coverage_levels = [1.0, 0.9, 0.8, 0.7, 0.5]
rows = {}
for name, score in RC_SCORES.items():
    coverage, risk = risk_coverage(y, p_ens, score)
    rows[name] = {f"keep {int(c * 100)}%": f"{risk[int(round(c * len(y))) - 1]:.3f}" for c in coverage_levels}
print(pd.DataFrame(rows).T.to_string())

# %%
def aurc_text(score):
    low, high = bootstrap_interval(lambda yy, pp, ss: aurc(yy, pp, ss), N, SEED, y, p_ens, score)
    return f"{aurc(y, p_ens, score):.4f} ({low:.4f} to {high:.4f})"


print("\nAURC (lower is better), 95% bootstrap interval")
print(pd.Series({name: aurc_text(s) for name, s in RC_SCORES.items()}).to_string())
print("Paired AURC difference to (a):")
for name in ["(c) epistemic alone", "(d) combined"]:
    low, high = bootstrap_interval(lambda yy, pp, s1, s2: aurc(yy, pp, s1) - aurc(yy, pp, s2), N, SEED, y, p_ens, RC_SCORES[name], score_a)
    print(f"  {name} minus (a): {aurc(y, p_ens, RC_SCORES[name]) - aurc(y, p_ens, score_a):+.4f} (95% interval {low:+.4f} to {high:+.4f})")

# %%
fig, ax = plt.subplots(figsize=(6, 4))
for (name, score), color in zip(RC_SCORES.items(), ["#4C78A8", "#F58518", "#54A24B"]):
    coverage, risk = risk_coverage(y, p_ens, score)
    ax.plot(coverage, risk, color=color, label=name)
ax.axhline(wrong.mean(), color="grey", linestyle="--", label="no filtering")
ax.set(xlabel="Coverage (share of molecules kept, most confident first)", ylabel="Error rate among kept molecules",
       title="Risk-coverage, validation")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "07a_risk_coverage.png", dpi=150)
plt.show()

# %% [markdown]
# ## 8. Similarity bins (applicability domain)
# Nearest-train Tanimoto similarity (Morgan bits, train molecules only), then three equal-count bins of the val molecules.

# %%
morgan = np.load(config.MORGAN_NPZ, allow_pickle=True)
row_of = {m: i for i, m in enumerate(morgan["mol_id"])}
train_fps = morgan["fp"][[row_of[g.mol_id] for g in train_graphs]]
val_fps = morgan["fp"][[row_of[m] for m in val_ids]]
similarity = nearest_train_similarity(val_fps, train_fps)
print(f"Nearest-train similarity of val molecules: median {np.median(similarity):.2f}, range {similarity.min():.2f} to {similarity.max():.2f}")

bin_index = pd.qcut(pd.Series(similarity).rank(method="first"), config.SIMILARITY_BINS, labels=False).to_numpy()  # 0 = lowest similarity
rows = []
for b in range(config.SIMILARITY_BINS):
    m = bin_index == b
    low, high = bootstrap_interval(np.mean, N, SEED, wrong[m])
    both = len(np.unique(y[m])) == 2
    rows.append({"bin": f"{['low', 'middle', 'high'][b]} ({similarity[m].min():.2f} to {similarity[m].max():.2f})",
                 "molecules": int(m.sum()), "positives": int(y[m].sum()),
                 "error rate": f"{wrong[m].mean():.3f} ({low:.3f} to {high:.3f})",
                 "mean total entropy": round(total[m].mean(), 3), "mean epistemic": round(epistemic[m].mean(), 4),
                 "ROC-AUC": round(roc_auc_score(y[m], p_ens[m]), 3) if both else "one class only"})
print(pd.DataFrame(rows).to_string(index=False))

# %%
def spearman_text(values):
    rho = spearmanr(similarity, values).correlation
    low, high = bootstrap_interval(lambda s, v: spearmanr(s, v).correlation, N, SEED, similarity, values)
    return rho, low, high


for name, values in [("error (0/1)", wrong), ("epistemic", epistemic), ("total entropy", total)]:
    rho, low, high = spearman_text(values)
    print(f"Spearman of similarity with {name}: {rho:+.2f} (95% interval {low:+.2f} to {high:+.2f})")
rho_e, _, high_e = spearman_text(wrong)
rho_u, _, high_u = spearman_text(epistemic)
print("\nDo predictions get worse as similarity falls?", "Yes, the correlation interval is below 0." if high_e < 0 else "Not supported by the interval.")
print("Does epistemic uncertainty grow as similarity falls?", "Yes, the correlation interval is below 0." if high_u < 0 else "Not supported by the interval.")

# %% [markdown]
# ## Findings
# - **Rebuilt predictions match** the 6D files (largest difference 8e-8).
# - **Calibration and accuracy (val).** Hybrid deep ensemble: ROC-AUC 0.908, NLL 0.231, ECE 0.013 (0.012 to 0.042). MC dropout (one
#   model, 30 passes) is close to the single seed (ROC-AUC 0.905, ECE 0.022). LR unweighted 0.892 / 0.249 / 0.024, hetero GNN ensemble
#   0.896 / 0.242 / 0.027. All intervals overlap; ECE intervals are wide with 77 positives, so no method is called better calibrated.
# - **Epistemic spread is small.** Mean epistemic is 0.0044 for the ensemble (members agree closely) and 0.0175 for MC dropout.
#   These two numbers measure different things (different models and noise), so they are not compared with each other.
# - **Total entropy is the same score as 0.5 - |p - 0.5|** (Spearman 1.000). It is not a separate method.
# - **Error detection (64 wrong of 618).** ROC-AUC: probability uncertainty (a) 0.882 (0.848 to 0.915); epistemic alone (c) 0.806
#   (0.763 to 0.845); combined (d) 0.865 (0.823 to 0.905). Paired differences to (a): (c) -0.076 (-0.110 to -0.044), (d) -0.017
#   (-0.031 to -0.007). Both are clearly worse than the plain probability. **The epistemic part does not add information beyond
#   the probability here.** The simple score is the best error detector found so far. Epistemic and (a) are strongly related (Spearman 0.90).
# - **Risk-coverage.** Error rate for all molecules 0.104. Keeping the 90% most confident by (a): 0.067; 80%: 0.038; 70%: 0.025; 50%: 0.003.
#   Epistemic alone is worse at every level except full coverage (0.086, 0.069, 0.046, 0.006). AURC: (a) 0.0194, (c) 0.0285, (d) 0.0230;
#   paired differences to (a) are +0.0092 (+0.0050 to +0.0144) and +0.0036 (+0.0008 to +0.0075), so (a) is lower (better) than both.
#   Filtering by confidence works: the error rate falls from 10% to under 4% when the least confident 20% are set aside.
# - **Similarity bins.** Error rate by nearest-train similarity (low / middle / high): 0.131 (0.087 to 0.175), 0.126 (0.083 to 0.170),
#   0.053 (0.029 to 0.087). Mean epistemic: 0.0050, 0.0049, 0.0032. Spearman of similarity with error -0.13 (-0.19 to -0.05) and with
#   epistemic -0.26 (-0.33 to -0.19). So predictions get somewhat worse and less certain as similarity falls. The effect is mostly a
#   step between the high bin and the rest, and it is weak. The high bin has only 11 positives and most molecules there are easy negatives,
#   so part of its low error rate is class balance, not similarity. The low and middle bins are not different.
# - **Limits.** 77 validation positives and 64 errors, so all intervals are wide. The models and settings were chosen on the same
#   validation set, so these numbers are optimistic for new data. The combined score is cross-validated on val only, with the same
#   64 errors used to fit and judge it. Nothing here uses the test set. Conformal prediction is Stage 7B.

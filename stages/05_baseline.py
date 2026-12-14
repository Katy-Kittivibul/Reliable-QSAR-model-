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
#   kernelspec:
#     display_name: tox21-qsar
#     language: python
#     name: tox21-qsar
# ---

# %% [markdown]
# # Stage 5: Descriptor baseline
# Three simple models on the scaled RDKit descriptors. Settings are chosen on validation only.
# The test set is not loaded anywhere in this stage.

# %%
import sys
from pathlib import Path

print("Python:", sys.executable)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score, roc_curve

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.metrics import bootstrap_ci, evaluate

BLUE, ORANGE, GREEN, GREY = "#4C78A8", "#F58518", "#54A24B", "#B0B0B0"

# %% [markdown]
# ## 1. Data: train and validation only

# %%
scaled = pd.read_csv(config.DESCRIPTORS_SCALED_CSV)
labels = pd.read_csv(config.TARGET_CSV)[["mol_id", "label"]]
data = scaled[scaled["split"].isin(["train", "val"])].merge(labels, on="mol_id", how="left")
assert data["label"].notna().all()

feature_columns = [c for c in scaled.columns if c not in ("mol_id", "split")]
train, val = data[data["split"] == "train"], data[data["split"] == "val"]
X_train, y_train = train[feature_columns], train["label"].to_numpy()
X_val, y_val = val[feature_columns], val["label"].to_numpy()

print("Train:", X_train.shape, "positives", y_train.sum())
print("Val:  ", X_val.shape, "positives", y_val.sum())
print(f"Random-guess PR-AUC (val positive rate): {y_val.mean():.3f}")

# %% [markdown]
# ## 2. Grid
# Exactly 9 settings, one seed (42) each. Fit on train, score on val.

# %%
SEED = config.SEED
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# model name -> {setting label: function(seed) that builds the model}
GRID = {
    "random_forest": {
        f"max_depth={d}": (lambda seed, d=d: RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", max_depth=d, n_jobs=-1, random_state=seed))
        for d in [8, 16, None]},
    "lightgbm": {
        f"num_leaves={n}": (lambda seed, n=n: LGBMClassifier(
            n_estimators=500, learning_rate=0.05, scale_pos_weight=scale_pos_weight, num_leaves=n,
            verbose=-1, random_state=seed))
        for n in [15, 31, 63]},
    "logistic_regression": {
        f"C={c}": (lambda seed, c=c: LogisticRegression(
            class_weight="balanced", max_iter=2000, C=c, random_state=seed))
        for c in [0.01, 0.1, 1]},
}


def run_trial(model_name, setting, seed, stage):
    """Fit on train, score on val. Returns (trial row, fitted model, val probabilities)."""
    model = GRID[model_name][setting](seed).fit(X_train, y_train)
    prob = model.predict_proba(X_val)[:, 1]
    scores = evaluate(y_val, prob)
    row = {"stage": stage, "model": model_name, "setting": setting, "seed": seed,
           "val_roc_auc": scores["roc_auc"], "val_pr_auc": scores["pr_auc"]}
    return row, model, prob


rows, fitted, probs = [], {}, {}
for model_name, settings in GRID.items():
    for setting in settings:
        row, fitted[model_name, setting], probs[model_name, setting] = run_trial(model_name, setting, SEED, "grid")
        rows.append(row)

grid = pd.DataFrame(rows)
print(grid.round(3).to_string(index=False))

# %% [markdown]
# ## 3. Best setting per model, repeated with seeds 0 to 4
# Best means highest validation ROC-AUC. Logistic regression is deterministic, so it runs once.

# %%
best_setting = grid.loc[grid.groupby("model")["val_roc_auc"].idxmax()].set_index("model")["setting"]
print("Best setting per model:", best_setting.to_dict())

seed_rows = []
for model_name, setting in best_setting.items():
    seeds = [SEED] if model_name == "logistic_regression" else config.FINAL_SEEDS
    seed_rows += [run_trial(model_name, setting, seed, "seeds")[0] for seed in seeds]

seed_runs = pd.DataFrame(seed_rows)
config.REPORTS.mkdir(parents=True, exist_ok=True)
pd.concat([grid, seed_runs]).to_csv(config.TRIALS_CSV, index=False)

summary = seed_runs.groupby("model")[["val_roc_auc", "val_pr_auc"]].agg(["mean", "std"]).fillna(0)
print(summary.round(3).to_string())

# %% [markdown]
# ## 4. Table with 95% bootstrap intervals
# Intervals use the seed-42 predictions on validation (1000 resamples).

# %%
def table_row(model_name):
    setting = best_setting[model_name]
    prob = probs[model_name, setting]
    roc_ci = bootstrap_ci(y_val, prob, roc_auc_score, config.N_BOOTSTRAP, SEED)
    pr_ci = bootstrap_ci(y_val, prob, average_precision_score, config.N_BOOTSTRAP, SEED)
    s = summary.loc[model_name]
    return {"model": model_name, "best_setting": setting,
            "roc_auc_mean": s[("val_roc_auc", "mean")], "roc_auc_std": s[("val_roc_auc", "std")],
            "pr_auc_mean": s[("val_pr_auc", "mean")], "pr_auc_std": s[("val_pr_auc", "std")],
            "roc_auc_ci_low": roc_ci[0], "roc_auc_ci_high": roc_ci[1],
            "pr_auc_ci_low": pr_ci[0], "pr_auc_ci_high": pr_ci[1]}


table = pd.DataFrame([table_row(m) for m in GRID])
random_guess = {"model": "random guess", "best_setting": "", "roc_auc_mean": 0.5, "pr_auc_mean": y_val.mean()}
table = pd.concat([table, pd.DataFrame([random_guess])], ignore_index=True)
table.to_csv(config.BASELINE_TABLE, index=False)


def pretty(row):
    if row["model"] == "random guess":
        return pd.Series({"model": row["model"], "setting": "", "val ROC-AUC": "0.500", "val PR-AUC": f"{row['pr_auc_mean']:.3f}",
                          "ROC-AUC 95% CI": "", "PR-AUC 95% CI": ""})
    return pd.Series({
        "model": row["model"], "setting": row["best_setting"],
        "val ROC-AUC": f"{row['roc_auc_mean']:.3f} +/- {row['roc_auc_std']:.3f}",
        "val PR-AUC": f"{row['pr_auc_mean']:.3f} +/- {row['pr_auc_std']:.3f}",
        "ROC-AUC 95% CI": f"{row['roc_auc_ci_low']:.3f} to {row['roc_auc_ci_high']:.3f}",
        "PR-AUC 95% CI": f"{row['pr_auc_ci_low']:.3f} to {row['pr_auc_ci_high']:.3f}"})


print(table.apply(pretty, axis=1).to_string(index=False))

# %% [markdown]
# ## 5. Choose the descriptor baseline
# Highest mean validation ROC-AUC wins. If the top two are within one std of each other
# (the larger of their two stds), pick the simpler one: logistic regression, then random forest, then LightGBM.

# %%
SIMPLICITY = ["logistic_regression", "random_forest", "lightgbm"]


def choose_baseline(table):
    models = table[table["model"] != "random guess"].sort_values("roc_auc_mean", ascending=False)
    first, second = models.iloc[0], models.iloc[1]
    gap = first["roc_auc_mean"] - second["roc_auc_mean"]
    allowed_gap = max(first["roc_auc_std"], second["roc_auc_std"])
    if gap <= allowed_gap:
        choice = min([first["model"], second["model"]], key=SIMPLICITY.index)
        why = (f"top two ({first['model']} {first['roc_auc_mean']:.3f}, {second['model']} {second['roc_auc_mean']:.3f}) "
               f"differ by {gap:.3f}, within one std ({allowed_gap:.3f}), so the simpler model is chosen")
    else:
        choice = first["model"]
        why = f"{choice} leads by {gap:.3f}, more than one std ({allowed_gap:.3f})"
    return choice, why


chosen, why = choose_baseline(table)
print("Descriptor baseline:", chosen, f"({best_setting[chosen]})")
print("Why:", why)

# %% [markdown]
# ## 6. Save the chosen model and its validation predictions

# %%
config.MODELS_DIR.mkdir(exist_ok=True)
chosen_key = (chosen, best_setting[chosen])
joblib.dump(fitted[chosen_key], config.BASELINE_MODEL)

val_pred = pd.DataFrame({"mol_id": val["mol_id"].to_numpy(), "y_true": y_val, "y_prob": probs[chosen_key]})
val_pred.to_csv(config.VAL_PRED_BASELINE, index=False)
print("Saved", config.BASELINE_MODEL.name, "and", config.VAL_PRED_BASELINE.name, val_pred.shape)

# %% [markdown]
# ## 7. Curves
# **Figure:** ROC curve (left) and precision-recall curve (right) on validation for the best setting of each model.
# The dotted line is random guessing.

# %%
colors = dict(zip(GRID, [BLUE, ORANGE, GREEN]))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
for model_name in GRID:
    prob = probs[model_name, best_setting[model_name]]
    fpr, tpr, _ = roc_curve(y_val, prob)
    precision, recall, _ = precision_recall_curve(y_val, prob)
    label = f"{model_name} ({best_setting[model_name]})"
    ax1.plot(fpr, tpr, color=colors[model_name], label=label)
    ax2.plot(recall, precision, color=colors[model_name], label=label)
ax1.plot([0, 1], [0, 1], ":", color=GREY)
ax2.axhline(y_val.mean(), ls=":", color=GREY)
ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (validation)")
ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (validation)")
ax1.legend(fontsize=8, loc="lower right")
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "05_baseline_curves.png", dpi=150)
plt.show()

# %% [markdown]
# ## 8. Sanity warning
# Validation ROC-AUC below 0.80 or above 0.95 would be unusual for this task.

# %%
all_trials = pd.read_csv(config.TRIALS_CSV)
odd = all_trials[(all_trials["val_roc_auc"] < 0.80) | (all_trials["val_roc_auc"] > 0.95)]
if len(odd):
    print("CHECK FOR BUG OR LEAKAGE")
    print(odd[["stage", "model", "setting", "seed", "val_roc_auc"]].round(3).to_string(index=False))
else:
    print("All validation ROC-AUC values are between 0.80 and 0.95.")
print("Trials:", len(all_trials), "| val ROC-AUC range:",
      f"{all_trials['val_roc_auc'].min():.3f} to {all_trials['val_roc_auc'].max():.3f}")

# %% [markdown]
# ## Findings
# - **All three models work, and the simplest one is best on ROC-AUC.** Validation ROC-AUC: logistic regression
#   0.892 (C=0.1), random forest 0.873 (max_depth=16), LightGBM 0.866 (num_leaves=63). Random guessing gives 0.5.
#   PR-AUC is 0.535 to 0.588 against a random-guess level of 0.125, so about 4 to 5 times better than chance.
# - **Chosen descriptor baseline: logistic regression (C=0.1).** It leads random forest by 0.018 ROC-AUC, more than
#   one std (0.003), so the tie rule did not need to decide. It is also the simplest model, so the choice is the same either way.
# - **The differences between models are small compared with the noise.** The 95% bootstrap intervals overlap a lot
#   (ROC-AUC: logistic 0.856 to 0.925, LightGBM 0.826 to 0.907), because validation has only 77 positives.
#   PR-AUC puts LightGBM first (0.588 vs 0.580), well within the noise.
# - **The seed std is almost zero for two models.** Logistic regression has one run. LightGBM without bagging is
#   deterministic, so its 5 seeds are identical. The "within one std" rule is therefore weak here, and the bootstrap
#   intervals are the better guide to how much to trust a gap.
# - **No sign of a bug or leakage:** all 20 trials are between 0.863 and 0.892 ROC-AUC. The test set was never loaded.
# - **A strong linear baseline sets the bar for the GNN.** A GNN has to beat about 0.89 ROC-AUC, and a gap smaller than
#   about 0.03 will not be distinguishable on 77 validation positives.

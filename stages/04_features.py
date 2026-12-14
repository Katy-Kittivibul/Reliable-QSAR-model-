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
# # Stage 4: Features
# RDKit descriptors with a preprocessor fitted on train only, Morgan fingerprints, and a first look
# at descriptors versus the NR-AhR label.

# %%
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.features import compute_descriptors, fit_preprocessor, morgan_fp, transform

RDLogger.DisableLog("rdApp.*")
PARTS = ["train", "val", "test"]
BLUE, ORANGE, GREY = "#4C78A8", "#F58518", "#B0B0B0"

# %% [markdown]
# ## 1. Raw descriptors for all molecules

# %%
target = pd.read_csv(config.TARGET_CSV)
split = pd.read_csv(config.SPLIT_CSV)
assert (target["mol_id"] == split["mol_id"]).all(), "split.csv rows must match the target file"
target["split"] = split["split"]

raw = compute_descriptors(target["smiles"])
print("Descriptor table:", raw.shape)
print("NaN values (inf was turned into NaN):", int(raw.isna().sum().sum()))
print("Columns with any NaN:", int((raw.isna().sum() > 0).sum()))

config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
raw.insert(0, "mol_id", target["mol_id"])
raw.to_csv(config.DESCRIPTORS_RAW_CSV, index=False)
raw = raw.drop(columns="mol_id")

# %% [markdown]
# ## 2. Fit the preprocessor on train only
# Rules in order: too many NaN, constant or near-constant, highly correlated. Then medians, clip limits and scaler.

# %%
is_part = {name: (target["split"] == name).to_numpy() for name in PARTS}
prep = fit_preprocessor(raw[is_part["train"]])

print("Start:", raw.shape[1], "descriptors")
print("Dropped for more than 5% NaN:        ", prep["dropped"]["nan"])
print("Dropped as constant or near-constant:", prep["dropped"]["constant"])
print("Dropped as correlated (> 0.95):      ", prep["dropped"]["correlated"])
print("Remaining:", len(prep["kept"]))

# %% [markdown]
# ## 3. Transform train, val and test

# %%
scaled, was_clipped = transform(raw, prep)

train_scaled = scaled[is_part["train"]]
print(f"Train mean of column means: {train_scaled.mean().mean():.3f} | mean of column std: {train_scaled.std().mean():.3f}")
print("\nMolecules with at least one clipped value:")
for name in PARTS:
    n = int(was_clipped[is_part[name]].sum())
    print(f"{name:6} {n:5} of {is_part[name].sum()} ({100 * n / is_part[name].sum():.1f}%)")

# %% [markdown]
# ## 4. Save preprocessor and scaled descriptors

# %%
config.MODELS_DIR.mkdir(exist_ok=True)
joblib.dump(prep, config.PREPROCESSOR)

scaled_out = scaled.copy()
scaled_out.insert(0, "split", target["split"])
scaled_out.insert(0, "mol_id", target["mol_id"])
scaled_out.to_csv(config.DESCRIPTORS_SCALED_CSV, index=False)
print("Saved", config.PREPROCESSOR.name, "and", config.DESCRIPTORS_SCALED_CSV.name, scaled_out.shape)

# %% [markdown]
# ### Check: nothing was fitted on val or test
# The stored medians, clip limits and scaler must match numbers computed from train rows only,
# and must differ from a fit on all rows (so the check can really fail).

# %%
def report(name, passed):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")


train_raw = raw[is_part["train"]]
kept = prep["kept"]
report("scaler saw exactly the train rows", prep["scaler"].n_samples_seen_ == is_part["train"].sum())
report("medians equal train medians", np.allclose(prep["medians"], train_raw[kept].median()))
report("clip limits equal train percentiles",
       np.allclose(prep["clip_high"], train_raw[kept].quantile(config.CLIP_PERCENTILES[1] / 100)))

all_rows_prep = fit_preprocessor(raw)
report("a fit on all rows would give different medians (check can fail)",
       not np.allclose(prep["medians"], all_rows_prep["medians"].reindex(kept)))

# %% [markdown]
# ## 5. Morgan fingerprints

# %%
fps = morgan_fp(target["smiles"])
np.savez_compressed(config.MORGAN_NPZ, mol_id=target["mol_id"].to_numpy(), fp=fps)
print("Fingerprints:", fps.shape, "| mean bits set per molecule:", round(float(fps.sum(axis=1).mean()), 1))

# %% [markdown]
# ## 6. Descriptors versus label (train only)
# Univariate ROC-AUC of each descriptor against NR-AhR. 0.5 means no signal.
# **Figure:** box plots of the top 4 descriptors, positives against negatives (scaled values).

# %%
label = target["label"].to_numpy()
y_train = label[is_part["train"]]
auc = pd.Series({c: roc_auc_score(y_train, train_scaled[c]) for c in prep["kept"]})
top = auc.reindex((auc - 0.5).abs().sort_values(ascending=False).index)
print("Top 15 descriptors by |AUC - 0.5| (train only):")
print(top.head(15).round(3).rename("AUC").to_string())

# %%
fig, axes = plt.subplots(1, 4, figsize=(11, 3.8))
for ax, name in zip(axes, top.index[:4]):
    groups = [train_scaled.loc[y_train == v, name] for v in (0, 1)]
    box = ax.boxplot(groups, tick_labels=["negative", "positive"], patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], [GREY, BLUE]):
        patch.set_facecolor(color)
    ax.set_title(f"{name}\nAUC {top[name]:.2f}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Scaled value (train)")
fig.tight_layout()
fig.savefig(config.FIGURES / "04_top_descriptors.png", dpi=150)
plt.show()

# %% [markdown]
# ## 7. Chemical space
# PCA fitted on scaled train descriptors, then val and test are projected onto it.
# **Figure:** left coloured by split, right coloured by NR-AhR label.

# %%
pca = PCA(n_components=2, random_state=config.SEED).fit(train_scaled)
coords = pca.transform(scaled)
print("Explained variance (PC1, PC2):", pca.explained_variance_ratio_.round(3), "| total:",
      round(float(pca.explained_variance_ratio_.sum()), 3))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
for name, color, size in [("train", GREY, 6), ("val", BLUE, 10), ("test", ORANGE, 10)]:
    ax1.scatter(*coords[is_part[name]].T, s=size, color=color, alpha=0.6, label=name, linewidths=0)
ax1.set_title("By split")
ax1.legend(markerscale=2)
for value, color, name in [(0, GREY, "negative"), (1, BLUE, "positive")]:
    ax2.scatter(*coords[label == value].T, s=6, color=color, alpha=0.6, label=name, linewidths=0)
ax2.set_title("By NR-AhR label")
ax2.legend(markerscale=2)
for ax in (ax1, ax2):
    ax.set_xlabel("PC1")
    ax.spines[["top", "right"]].set_visible(False)
ax1.set_ylabel("PC2")
fig.tight_layout()
fig.savefig(config.FIGURES / "04_chemical_space.png", dpi=150)
plt.show()

# %% [markdown]
# ## Findings
# - **217 RDKit descriptors, 155 kept.** No NaN or inf appeared. 34 were dropped as constant or near-constant and
#   28 as correlated (> 0.95). All rules were decided on train rows only, and the check cell proves it.
# - **Simple ring features carry the most signal for NR-AhR.** Aromatic rings (AUC 0.75), aromatic carbocycles (0.73),
#   and low FractionCSP3 (0.23, so flat molecules are positive). This matches the biology: AhR binds flat aromatic molecules.
# - **Clipping is common.** 24.5% of train, 29.6% of val and 30.7% of test molecules have at least one clipped value.
#   Val and test are a bit higher, as expected for rarer scaffolds. A flag that fires on about a quarter of molecules is
#   weak as an out-of-domain signal, so Stage 7 should rely on similarity to train instead.
# - **PCA explains only 26% of the variance in two components,** so the plot is a rough picture. Still, positives sit in
#   a lower band than negatives, and val and test overlap train, with a few far outliers (large molecules).
# - **Fingerprints are sparse:** about 29 bits set out of 2048 per molecule.

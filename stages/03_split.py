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
# # Stage 3: Split
# Balanced scaffold split of the NR-AhR molecules into train, validation and test.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import DataStructs, RDLogger

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.features import morgan_bitvects
from src.splits import get_scaffold, scaffold_split

RDLogger.DisableLog("rdApp.*")
PARTS = ["train", "val", "test"]

# %% [markdown]
# ## 1. Scaffold group per molecule
# Each ring scaffold is one group. Each acyclic molecule is its own group.

# %%
df = pd.read_csv(config.TARGET_CSV)
df["group"] = [get_scaffold(s, i) for s, i in zip(df["smiles"], df["mol_id"])]
df["acyclic"] = df["group"].str.startswith("acyclic_")

group_sizes = df["group"].value_counts()
print("Molecules:", len(df))
print("Groups:", len(group_sizes), "| largest group:", group_sizes.iloc[0], "molecules")

# %% [markdown]
# ## 2. Split

# %%
df["split"] = scaffold_split(df, config.SPLIT_FRACTIONS, config.SEED)
print(df["split"].value_counts().reindex(PARTS).to_string())

# %% [markdown]
# ## 3. Checks

# %%
def report(name, passed):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")


groups_per_scaffold = df.groupby("group")["split"].nunique()
report("no scaffold group appears in more than one part", (groups_per_scaffold == 1).all())
report("every molecule is in exactly one part",
       df["split"].isin(PARTS).all() and df["mol_id"].is_unique and len(df) == df["split"].notna().sum())

summary = df.groupby("split").agg(molecules=("label", "size"), positives=("label", "sum"),
                                  acyclic=("acyclic", "sum")).reindex(PARTS)
summary["positive_rate_%"] = (100 * summary["positives"] / summary["molecules"]).round(1)
summary["share_%"] = (100 * summary["molecules"] / len(df)).round(1)
summary.index.name = "Part"
print()
print(summary.rename(columns={"positive_rate_%": "positive_rate", "share_%": "share"}).to_string())

# %% [markdown]
# ## 4. Scaffold split vs random split
# For each validation and test molecule: the highest Tanimoto similarity to any training molecule
# (Morgan radius 2, 2048 bits). Lower similarity means a harder test.

# %%
def nearest_train_similarity(fps, split):
    """For each val/test molecule, the best similarity to a training molecule."""
    train_fps = [fps[i] for i in np.flatnonzero(split == "train")]
    rows = np.flatnonzero(split != "train")
    best = [max(DataStructs.BulkTanimotoSimilarity(fps[i], train_fps)) for i in rows]
    return pd.Series(best, index=rows)


def random_split(n, fractions, seed):
    """Random split with the same part sizes as the fractions."""
    order = np.random.default_rng(seed).permutation(n)
    n_train, n_val = round(n * fractions[0]), round(n * fractions[1])
    split = np.empty(n, dtype=object)
    split[order[:n_train]] = "train"
    split[order[n_train:n_train + n_val]] = "val"
    split[order[n_train + n_val:]] = "test"
    return split


fps = morgan_bitvects(df["smiles"])
scaffold_sim = nearest_train_similarity(fps, df["split"].to_numpy())
random_labels = random_split(len(df), config.SPLIT_FRACTIONS, config.SEED)
random_sim = nearest_train_similarity(fps, random_labels)

def similarity_row(sim, labels):
    by_part = sim.groupby(labels[sim.index]).mean()
    return {"Validation and test together": sim.mean(), "Val": by_part["val"], "Test": by_part["test"]}


similarity = pd.DataFrame({
    "Scaffold": similarity_row(scaffold_sim, df["split"].to_numpy()),
    "Random": similarity_row(random_sim, random_labels),
}).T.round(3)
similarity.index.name = "Split"
print("Mean similarity to nearest training molecule")
print(similarity.to_string())

# %%
fig, ax = plt.subplots(figsize=(6, 4))
box = ax.boxplot([scaffold_sim, random_sim], tick_labels=["Scaffold split", "Random split"],
                 patch_artist=True, showmeans=True)
for patch, color in zip(box["boxes"], ["#4C78A8", "#B0B0B0"]):
    patch.set_facecolor(color)
ax.set_ylabel("Similarity to nearest training molecule")
ax.set_title("Validation and test molecules: how close to training?")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "03_similarity_scaffold_vs_random.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Save

# %%
df[["mol_id", "split"]].to_csv(config.SPLIT_CSV, index=False)
print("Saved", config.SPLIT_CSV.name, df[["mol_id", "split"]].shape)

# %% [markdown]
# ## Findings
#
# | Part | Molecules | Positives | Acyclic | Positive rate | Share |
# |---|---|---|---|---|---|
# | train | 4948 | 592 | 1048 | 12.0% | 80.0% |
# | val | 618 | 77 | 192 | 12.5% | 10.0% |
# | test | 619 | 77 | 197 | 12.4% | 10.0% |
#
# | Split | Validation and test together | Val | Test |
# |---|---|---|---|
# | Scaffold | 0.520 | 0.516 | 0.524 |
# | Random | 0.585 | 0.586 | 0.583 |
#
# - **All checks pass.** No scaffold is shared between parts, and every molecule is in one part.
# - **Sizes and rates are well balanced.** 4948 / 618 / 619 molecules, 592 / 77 / 77 positives,
#   positive rate 12.0% / 12.5% / 12.4%. Validation and test each hold only 77 positives, so metrics will be noisy.
# - **Acyclic molecules are in every part** (1048 / 192 / 197), so the test set looks like typical screening data.
# - **The scaffold test is harder, but only a little.** Mean nearest-train similarity is 0.52 (scaffold) vs 0.585
#   (random). Acyclic molecules are small and often resemble something in train, which keeps the gap modest.
# - **The largest group (1218 molecules, mostly benzene) sits in train**, so train has the most common chemistry
#   and test holds the rarer scaffolds.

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
# # Stage 1B: Clean Tox21
# Clean every SMILES, drop what cannot be used, merge duplicates, save the result.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.data import clean_smiles

raw = pd.read_csv(config.RAW_CSV)
print("Raw shape:", raw.shape)

# %% [markdown]
# ## 1. Clean every SMILES

# %%
results = raw["smiles"].map(clean_smiles)
df = raw.rename(columns={"smiles": "original_smiles"})
df["smiles"] = [r[0] for r in results]
df["reason"] = [r[1] for r in results]

print(df["reason"].value_counts().to_string())

# %% [markdown]
# ## 2. Drop rows with no clean SMILES (and log them)

# %%
dropped = df[df["smiles"].isna()]
config.REPORTS.mkdir(parents=True, exist_ok=True)
dropped[["mol_id", "original_smiles", "reason"]].to_csv(config.CLEANING_LOG, index=False)

kept = df[df["smiles"].notna()].reset_index(drop=True)
print(f"Dropped {len(dropped)} rows, kept {len(kept)}. Log: {config.CLEANING_LOG.name}")

# %% [markdown]
# ## 3. Merge duplicates (same cleaned SMILES)
# Per assay: labels agree or one is missing, take the non-missing value. Conflict, set NaN.
# Keep the first mol_id.

# %%
def merge_labels(values):
    """Merge one assay's labels from a duplicate group."""
    found = values.dropna().unique()
    return found[0] if len(found) == 1 else np.nan


def merge_group(group):
    """Merge a duplicate group into one row: first mol_id, merged labels."""
    row = group.iloc[0].copy()
    for task in config.TASKS:
        row[task] = merge_labels(group[task])
    return row


is_dup = kept["smiles"].duplicated(keep=False)
dup_groups = kept[is_dup].groupby("smiles", sort=False)
n_conflicts = sum(
    (g[task].dropna().nunique() > 1) for _, g in dup_groups for task in config.TASKS
)
print("Duplicate groups:", dup_groups.ngroups)
print("Rows in those groups:", is_dup.sum())
print("Conflicting (group, assay) pairs set to NaN:", n_conflicts)

merged = [merge_group(g) for _, g in dup_groups]
clean = pd.concat([kept[~is_dup], pd.DataFrame(merged)])
clean = clean.loc[clean["mol_id"].map({m: i for i, m in enumerate(kept["mol_id"])}).sort_values().index]

# %% [markdown]
# ## 4. Save

# %%
columns = ["mol_id", "smiles", "original_smiles"] + config.TASKS
clean = clean[columns].reset_index(drop=True)
config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
clean.to_csv(config.PROCESSED_CSV, index=False)
print("Saved", config.PROCESSED_CSV.name, clean.shape)

# %% [markdown]
# ## 5. Before and after

# %%
def summarise(frame):
    return pd.DataFrame({"positives": frame[config.TASKS].eq(1).sum(),
                         "missing": frame[config.TASKS].isna().sum()})


table = summarise(raw).join(summarise(clean), lsuffix="_before", rsuffix="_after")
table.loc["ROWS"] = [len(raw), len(raw), len(clean), len(clean)]
print(table.astype(int).to_string())

# %% [markdown]
# ## 6. Figure: rows removed per reason

# %%
counts = dropped["reason"].value_counts()
config.FIGURES.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(counts.index, counts.values, color="#4C78A8")
for i, v in enumerate(counts.values):
    ax.text(i, v, str(v), ha="center", va="bottom")
ax.set_ylabel("Rows removed")
ax.set_title("Rows removed per reason")
ax.spines[["top", "right"]].set_visible(False)
plt.xticks(rotation=20)
plt.tight_layout()
fig.savefig(config.FIGURES / "01_rows_removed.png", dpi=150)
plt.show()

# %% [markdown]
# **What I did:** cleaned every SMILES with `clean_smiles`, dropped unusable rows (logged in
# `reports/cleaning_log.csv`), merged duplicates and saved `tox21_clean.csv`.
#
# **What I saw:** 7831 rows in, 7410 out. Rows dropped: 206 non-organic elements, 25 metal salts,
# 8 invalid SMILES. 206 more lost a salt but were kept. 139 duplicate groups appeared only after
# cleaning (none in the raw data), with 72 label conflicts set to NaN. Positives per assay fell by about 5%.
#
# **What it means:** the table has one row per molecule and keeps missing labels as NaN. Duplicates are
# gone, so the same molecule cannot land in both train and test later.

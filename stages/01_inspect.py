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
# # Stage 1A: Inspect Tox21
# Look at the raw data and count possible problems. Nothing is changed or saved.

# %%
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config

RARE_LIMIT = 20
RDLogger.DisableLog("rdApp.*")  # we count the failures ourselves

df = pd.read_csv(config.RAW_CSV)
print("Shape:", df.shape)

# %% [markdown]
# ## 1. IDs and missing values

# %%
missing_id = df["mol_id"].isna().sum()
missing_smiles = df["smiles"].isna().sum()
repeated_id = df["mol_id"].dropna().duplicated().sum()

print("mol_id unique:", df["mol_id"].is_unique)
print("Repeated mol_id:", repeated_id)
print("Missing mol_id:", missing_id)
print("Missing smiles:", missing_smiles)

# %% [markdown]
# ## 2. Invalid SMILES

# %%
mols = pd.Series(
    [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in df["smiles"]],
    index=df.index,
    dtype=object,
)
is_valid = mols.notna()
valid = df[is_valid]
valid_mols = mols[is_valid]

print("Invalid SMILES:", (~is_valid).sum())
print(df.loc[~is_valid, ["mol_id", "smiles"]].to_string(index=False))

# %% [markdown]
# ## 3. Multi-fragment SMILES

# %%
has_dot = df["smiles"].str.contains(".", regex=False, na=False)

print("Multi-fragment SMILES:", has_dot.sum())
print(df.loc[has_dot, ["mol_id", "smiles"]].head().to_string(index=False))

# %% [markdown]
# ## 4. Charged molecules

# %%
charge = valid_mols.map(Chem.GetFormalCharge)
is_charged = charge != 0

print("Molecules with non-zero total charge:", is_charged.sum())
print("Molecules per total charge:")
print(charge[is_charged].value_counts().sort_index().to_string())
print(valid[is_charged].assign(charge=charge)[["mol_id", "charge", "smiles"]].head().to_string(index=False))

# %% [markdown]
# ## 5. Elements
# Hydrogen is not counted, because SMILES usually leaves it implicit.

# %%
elements = valid_mols.map(lambda m: {a.GetSymbol() for a in m.GetAtoms()} - {"H"})
element_counts = pd.Series(Counter(e for found in elements for e in found)).sort_values(ascending=False)
rare = element_counts[element_counts < RARE_LIMIT]

print("Molecules per element:")
print(element_counts.to_string())
print(f"\nRare elements (fewer than {RARE_LIMIT} molecules): {len(rare)}")
has_rare = elements.map(lambda found: bool(found & set(rare.index)))
print("Molecules with at least one rare element:", has_rare.sum())

# %%
print("Up to 2 examples per rare element:")
for element in rare.index:
    examples = valid[elements.map(lambda found: element in found)].head(2)
    for row in examples.itertuples():
        print(f"{element:3} {row.mol_id:10} {row.smiles}")

# %%
no_carbon = elements.map(lambda found: "C" not in found)

print("Molecules without any carbon (inorganic):", no_carbon.sum())
print(valid.loc[no_carbon, ["mol_id", "smiles"]].head().to_string(index=False))

# %% [markdown]
# ## 6. Duplicates
# Two rows are duplicates if they give the same canonical SMILES.

# %%
canonical = valid_mols.map(Chem.MolToSmiles)
duplicates = valid.assign(canonical=canonical)
duplicates = duplicates[duplicates["canonical"].duplicated(keep=False)]
groups = duplicates.groupby("canonical")

# A conflict: within one group, the same assay has both a 0 and a 1
conflicts = groups[config.TASKS].nunique() > 1
conflict_groups = conflicts[conflicts.any(axis=1)]

print("Canonical SMILES appearing more than once:", groups.ngroups)
print("Rows in those groups:", len(duplicates))
print("Groups with conflicting labels:", len(conflict_groups))

# %%
print("No duplicate groups found." if groups.ngroups == 0 else "5 example groups (conflicting ones first):")
shown = list(conflict_groups.index) + [g for g in groups.groups if g not in conflict_groups.index]
for smiles in shown[:5]:
    group = groups.get_group(smiles)
    bad_assays = [t for t in config.TASKS if conflicts.loc[smiles, t]]
    print("\nCanonical:", smiles)
    print("Conflicting assays:", bad_assays or "none")
    print(group[["mol_id", "smiles"]].to_string(index=False))
    if bad_assays:
        print(group[["mol_id"] + bad_assays].to_string(index=False))

# %% [markdown]
# ## 7. Labels

# %%
for task in config.TASKS:
    print(f"{task:15} {sorted(df[task].dropna().unique().tolist())}")

bad_labels = (df[config.TASKS].notna() & ~df[config.TASKS].isin([0, 1])).sum().sum()
print("\nLabels that are not 0, 1 or NaN:", bad_labels)

# %%
missing_labels = df[config.TASKS].isna().sum()
label_table = pd.DataFrame({
    "missing": missing_labels,
    "missing %": (100 * missing_labels / len(df)).round(1),
})
print(label_table.to_string())

no_labels = df[config.TASKS].isna().all(axis=1).sum()
all_labels = df[config.TASKS].notna().all(axis=1).sum()
print("\nMolecules with no labels at all:", no_labels)
print("Molecules with all 12 labels:", all_labels)

# %% [markdown]
# ## 8. Size (heavy atoms = all atoms except hydrogen)

# %%
size = valid_mols.map(lambda m: m.GetNumHeavyAtoms())

print("Min:", size.min())
print("1st percentile:", size.quantile(0.01))
print("Median:", size.median())
print("99th percentile:", size.quantile(0.99))
print("Max:", size.max())

# %%
sized = valid.assign(heavy_atoms=size).sort_values("heavy_atoms", kind="stable")
columns = ["mol_id", "heavy_atoms", "smiles"]

print("5 smallest:")
print(sized[columns].head().to_string(index=False))
print("\n5 largest:")
print(sized[columns].tail().to_string(index=False))

# %% [markdown]
# ## Summary

# %%
summary = {
    "Rows": len(df),
    "Missing mol_id": missing_id,
    "Missing smiles": missing_smiles,
    "Repeated mol_id": repeated_id,
    "Invalid SMILES": (~is_valid).sum(),
    "Multi-fragment SMILES": has_dot.sum(),
    "Charged molecules (total charge not 0)": is_charged.sum(),
    "Different elements": len(element_counts),
    f"Rare elements (< {RARE_LIMIT} molecules)": len(rare),
    "Molecules with a rare element": has_rare.sum(),
    "Molecules without carbon": no_carbon.sum(),
    "Duplicate canonical SMILES (groups)": groups.ngroups,
    "Rows in duplicate groups": len(duplicates),
    "Duplicate groups with label conflicts": len(conflict_groups),
    "Labels not 0/1/NaN": bad_labels,
    "Missing labels (all assays)": missing_labels.sum(),
    "Molecules with no labels": no_labels,
    "Molecules with all 12 labels": all_labels,
    "Heavy atoms, min": size.min(),
    "Heavy atoms, median": int(size.median()),
    "Heavy atoms, max": size.max(),
}
print(pd.Series(summary).to_string())

# %% [markdown]
# **What I did:** ran 8 checks on the raw data without changing it.
#
# **What I saw:** 8 SMILES fail to parse (all aluminium compounds), 245 have several fragments,
# 546 are charged, 80 have no carbon, and there are no duplicate canonical SMILES. Many labels are missing.
#
# **What it means:** cleaning must handle salts, charges and metals. Duplicates must be checked again
# after cleaning, because removing salts can make two rows identical.

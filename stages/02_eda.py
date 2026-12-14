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
# # Stage 2: EDA
# Look at the cleaned data. Nothing is filtered or changed, and no target is chosen here.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config

RDLogger.DisableLog("rdApp.*")
BLUE = "#4C78A8"
config.FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(config.PROCESSED_CSV)
labels = df[config.TASKS]
print("Shape:", df.shape)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURES / name, dpi=150)
    plt.show()


def bar(values, ylabel, title, name, fmt="{:.1f}"):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(values.index, values.values, color=BLUE)
    for i, v in enumerate(values.values):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save(fig, name)


def histogram(values, xlabel, title, bins=30):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(values, bins=bins, color=BLUE)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Molecules")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


# %% [markdown]
# ## 1. Missing labels per assay
# **Figure:** share of molecules with no label for each assay. A high bar means fewer molecules to learn from.

# %%
missing_pct = 100 * labels.isna().mean()
bar(missing_pct, "Missing labels (%)", "Missing labels per assay", "02_missing_per_assay.png")
print(missing_pct.round(1).to_string())

# %% [markdown]
# ## 2. Positive rate per assay
# **Figure:** share of positives among labelled molecules. Low bars mean strong class imbalance.

# %%
n_labelled = labels.notna().sum()
n_pos = labels.eq(1).sum()
pos_rate = 100 * n_pos / n_labelled
bar(pos_rate, "Positives among labelled (%)", "Positive rate per assay", "02_positive_rate.png")

imbalance = ((n_labelled - n_pos) / n_pos).round(1)
print("Imbalance ratio (negatives per positive):")
print(imbalance.to_string())

# %% [markdown]
# ## 3. Labelled assays per molecule
# **Figure:** how many of the 12 assays have a label, per molecule.

# %%
n_per_mol = labels.notna().sum(axis=1)
fig, ax = histogram(n_per_mol, "Labelled assays", "Labelled assays per molecule", bins=np.arange(-0.5, 13.5, 1))
ax.set_xticks(range(13))
save(fig, "02_labels_per_molecule.png")
print(n_per_mol.value_counts().sort_index().to_string())
print("Molecules with all 12 labels:", (n_per_mol == 12).sum(), "| with fewer than 6:", (n_per_mol < 6).sum())

# %% [markdown]
# ## 4. Label correlation between assays
# **Figure:** correlation of labels, using only molecules labelled in both assays. Strong values hint that
# assays often flag the same molecules.

# %%
corr = labels.corr()  # pairwise: only molecules labelled in both assays
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, annot_kws={"size": 7}, ax=ax)
ax.set_title("Label correlation (pairwise)")
save(fig, "02_label_correlation.png")

pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().sort_values(ascending=False)
print("Top 5 pairs:")
print(pairs.head(5).round(2).to_string())

# %% [markdown]
# ## 5. Molecule size and Lipinski
# **Figures:** heavy atom count and molecular weight. Lipinski's rule of five is only described, nothing is filtered.

# %%
mols = df["smiles"].map(Chem.MolFromSmiles)
df["heavy_atoms"] = mols.map(lambda m: m.GetNumHeavyAtoms())
df["mol_weight"] = mols.map(Descriptors.MolWt)

fig, ax = histogram(df["heavy_atoms"], "Heavy atoms", "Heavy atom count", bins=40)
save(fig, "02_heavy_atoms.png")
fig, ax = histogram(df["mol_weight"], "Molecular weight (Da)", "Molecular weight", bins=40)
save(fig, "02_mol_weight.png")
print(df[["heavy_atoms", "mol_weight"]].describe().round(1).to_string())

# %%
def count_violations(m):
    rules = [Descriptors.MolWt(m) > config.LIPINSKI["MW"],
             Descriptors.MolLogP(m) > config.LIPINSKI["logP"],
             Lipinski.NumHDonors(m) > config.LIPINSKI["HBD"],
             Lipinski.NumHAcceptors(m) > config.LIPINSKI["HBA"]]
    return sum(rules)


violations = mols.map(count_violations)
print(f"Pass all 4 Lipinski rules: {100 * (violations == 0).mean():.1f}%")
print(f"At most 1 violation:       {100 * (violations <= 1).mean():.1f}%")

# %% [markdown]
# ## 6. Bemis-Murcko scaffolds
# A scaffold is the ring system of a molecule plus the links between rings. Acyclic molecules have an empty scaffold.

# %%
df["scaffold"] = mols.map(lambda m: MurckoScaffold.MurckoScaffoldSmiles(mol=m))
is_acyclic = df["scaffold"] == ""
ring_counts = df.loc[~is_acyclic, "scaffold"].value_counts()

print("Unique scaffolds (rings only):", len(ring_counts))
print(f"Acyclic molecules (empty scaffold): {is_acyclic.sum()} ({100 * is_acyclic.mean():.1f}%)")
print("Scaffolds with 1 molecule:", (ring_counts == 1).sum(), f"({100 * (ring_counts == 1).mean():.0f}% of scaffolds)")
print("\nTop 10 scaffolds:")
print(ring_counts.head(10).to_string())

# %% [markdown]
# **Figure:** how many molecules share each scaffold (log scale). Many scaffolds with one molecule means
# a scaffold split will put most chemistry in different sets.

# %%
fig, ax = histogram(ring_counts, "Molecules per scaffold", "Molecules per scaffold",
                    bins=np.arange(0.5, 40.5, 1))
ax.set_yscale("log")
ax.set_ylabel("Scaffolds (log)")
save(fig, "02_molecules_per_scaffold.png")
print("Largest scaffold group:", ring_counts.max(), "molecules")

# %% [markdown]
# ## 7. Example molecules
# **Figures:** 8 positive (top) and 8 negative (bottom) molecules, chosen at random with the fixed seed.

# %%
def draw_examples(task):
    rng = np.random.default_rng(config.SEED)
    picks = []
    for value in (1, 0):
        rows = df[df[task] == value]
        picks.append(rows.iloc[rng.choice(len(rows), 8, replace=False)])
    chosen = pd.concat(picks)
    legends = [f"{'pos' if v == 1 else 'neg'} {i}" for v, i in zip(chosen[task], chosen["mol_id"])]
    img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in chosen["smiles"]],
                               molsPerRow=4, subImgSize=(250, 200), legends=legends,
                               returnPNG=False)  # PIL image, so it also works inside Jupyter
    img.save(str(config.FIGURES / f"02_examples_{task}.png"))
    return img


draw_examples("NR-AhR")

# %%
draw_examples("SR-MMP")

# %% [markdown]
# ## 8. Target selection table
# One row per assay. Positive scaffolds count rings only (acyclic positives are left out of the two scaffold columns).

# %%
MEANING = {
    "NR-AR": "Androgen receptor activation (male hormone)",
    "NR-AR-LBD": "Androgen receptor, ligand-binding part only",
    "NR-AhR": "Aryl hydrocarbon receptor, dioxin-like response",
    "NR-Aromatase": "Aromatase enzyme inhibition (estrogen synthesis)",
    "NR-ER": "Estrogen receptor activation (female hormone)",
    "NR-ER-LBD": "Estrogen receptor, ligand-binding part only",
    "NR-PPAR-gamma": "PPAR-gamma activation (fat, sugar metabolism)",
    "SR-ARE": "Oxidative stress response (Nrf2 pathway)",
    "SR-ATAD5": "DNA damage and replication stress",
    "SR-HSE": "Heat shock stress response",
    "SR-MMP": "Mitochondrial membrane potential loss",
    "SR-p53": "p53 DNA damage pathway activation",
}


def target_row(task):
    positives = df[df[task] == 1]
    scaffolds = positives.loc[positives["scaffold"] != "", "scaffold"]
    return {
        "assay": task,
        "labelled": int(n_labelled[task]),
        "positives": len(positives),
        "positive_rate_pct": round(pos_rate[task], 1),
        "positive_scaffolds": scaffolds.nunique(),
        "positives_per_scaffold": round(len(scaffolds) / scaffolds.nunique(), 2),
        "meaning": MEANING[task],
    }


target_table = pd.DataFrame([target_row(t) for t in config.TASKS])
target_table.to_csv(config.TARGET_TABLE, index=False)
print(target_table.to_string(index=False))

# %% [markdown]
# ## 9. Positive overlap
# For each assay: how many positives are also positive in at least one other assay. A high share can point to
# promiscuous or cytotoxic compounds rather than a specific effect.

# %%
def overlap_row(task):
    positives = labels[labels[task] == 1]
    others = positives.drop(columns=task).eq(1).any(axis=1)
    return {"assay": task, "positives": len(positives), "also_positive_elsewhere": int(others.sum()),
            "share_pct": round(100 * others.mean(), 1)}


overlap = pd.DataFrame([overlap_row(t) for t in config.TASKS]).set_index("assay")
print(overlap.to_string())

n_pos_assays = labels.eq(1).sum(axis=1)
print("\nMolecules positive in 0, 1, 2, 3+ assays:")
print(n_pos_assays.clip(upper=3).value_counts().sort_index().to_string())

# %% [markdown]
# ## Findings that affect modelling
# - **Class imbalance is strong.** Positive rate ranges from 2.7% (PPAR-gamma) to 15.9% (SR-MMP). Use ROC-AUC and
#   PR-AUC, never accuracy, and consider class weights.
# - **Missing labels are not random.** 22% of molecules have fewer than 12 labels, and 351 molecules are labelled only
#   in SR-ARE and SR-HSE. Models need a masked loss.
# - **Most positives are not specific.** 68% to 98% of positives in each assay are also positive elsewhere. NR-AR-LBD,
#   NR-ER-LBD and SR-ATAD5 are above 90%. Cytotoxic or promiscuous compounds may drive some of the signal.
# - **Scaffolds are small groups.** 2246 ring scaffolds, 76% have one molecule, but benzene alone holds 1437 molecules and
#   21% of molecules are acyclic. A scaffold split will be uneven, so check set sizes and positive rates.
# - **Small positive counts.** Rarer assays have 163 to 330 positives in 94 to 337 scaffolds, so validation and test
#   sets will hold only a few dozen positives.
# - **Size is mostly drug-like.** 85% pass all four Lipinski rules, but molecular weight reaches 1878 Da, so descriptors
#   need scaling and outlier handling.

# %% [markdown]
# ## 10. Target decision: NR-AhR
# Chosen after reading the target table. Keep only molecules labelled for the target.

# %%
target = df.loc[df[config.TARGET].notna(), ["mol_id", "smiles", config.TARGET]]
target = target.rename(columns={config.TARGET: "label"}).astype({"label": int})
target.to_csv(config.TARGET_CSV, index=False)

print("Target:", config.TARGET)
print("Rows:", len(target))
print("Positives:", target["label"].sum())
print(f"Positive rate: {100 * target['label'].mean():.1f}%")

# %% [markdown]
# How many of the other 11 assays label each target molecule? Count them.

# %%
other_tasks = [t for t in config.TASKS if t != config.TARGET]
other_counts = df.loc[df[config.TARGET].notna(), other_tasks].notna().sum(axis=1)

print("Labels in the other 11 assays, per target molecule")
print(f"Mean: {other_counts.mean():.1f} | Minimum: {other_counts.min()}")
print("Molecules with at least 6 other labels:", (other_counts >= 6).sum())

# %% [markdown]
# Expected size of an 80/10/10 split. A scaffold split will be less even than this.

# %%
n, pos = len(target), int(target["label"].sum())
sizes = [round(n * f) for f in config.SPLIT_FRACTIONS[:2]]
positives = [round(pos * f) for f in config.SPLIT_FRACTIONS[:2]]
sizes.append(n - sum(sizes))  # the test set takes the remainder
positives.append(pos - sum(positives))
for name, size, p in zip(["train", "validation", "test"], sizes, positives):
    print(f"{name:11} molecules {size:5}  positives {p:4}")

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
# # Stage 10: External screening (10A, 10B, 10C)
# Pre-registered in PLAN.md (tag `stage10-prereg`). The model, thresholds and settings are frozen: nothing is tuned on these results.
# 10A: ChEMBL AhR actives vs decoys. 10B: approved drugs. 10C: `src/screen.py` reproduces the stored test predictions.
# Tox21 test molecules and labels may be used here because 11C is done.

# %%
import hashlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, rdMolDescriptors
from sklearn.metrics import roc_auc_score, roc_curve

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import chembl, config
from src.data import clean_smiles
from src.graphs import heavy_atom_mol
from src.screen import conformal_thresholds, screen_smiles, set_names, train_fingerprints
from src.uq import bootstrap_interval, nearest_train_similarity, predict_sets

T = config.get_decision_t()
SEEDS = config.FINAL_SEEDS
AGONIST_COLOUR, ANTAGONIST_COLOUR = "#1b6ca8", "#c8553d"
version, released = chembl.release()
print(f"ChEMBL release: {version} ({released}). Decision threshold {T:.4f}. Similarity cut {config.SIMILARITY_MIN}.")

# The Tox21 table (cleaned, with splits and real NR-AhR labels), used for the overlap check
tox21 = pd.read_csv(config.PROCESSED_CSV).merge(pd.read_csv(config.SPLIT_CSV), on="mol_id")
tox21_info = tox21.drop_duplicates("smiles").set_index("smiles")[["split", config.TARGET, "mol_id"]]
print(f"Tox21 cleaned molecules: {len(tox21)} (unique canonical SMILES {len(tox21_info)})")

# %% [markdown]
# ## 10A. Step 1: ChEMBL AhR target and activities
# Target found by target search (human aryl hydrocarbon receptor, the same species as the Tox21 cells).
# Filters (pre-registered): type in EC50, IC50, AC50, Potency; relation "="; units nM; value > 0. Active if the median value
# of the molecule is at most 10000 nM. Group by keywords in the assay description.

# %%
target = chembl._get(f"{config.CHEMBL_API}/target/{config.AHR_TARGET_ID}.json")
print(f"Target: {target['target_chembl_id']} | {target['pref_name']} | {target['organism']} | {target['target_type']}")
acts = pd.DataFrame(chembl.fetch_all("activity", {"target_chembl_id": config.AHR_TARGET_ID}, "ahr_activities", "activities"))
steps = [("all activities on the AhR target", len(acts))]
acts = acts[acts["standard_type"].isin(config.CHEMBL_ACTIVITY_TYPES)]
steps.append((f"type in {config.CHEMBL_ACTIVITY_TYPES}", len(acts)))
acts = acts[acts["standard_relation"] == "="]
steps.append(("relation '='", len(acts)))
acts = acts[acts["standard_units"] == "nM"]
steps.append(("units nM", len(acts)))
acts = acts.assign(value=pd.to_numeric(acts["standard_value"], errors="coerce"))
acts = acts[acts["value"] > 0]
steps.append(("value > 0", len(acts)))
acts = acts[acts["canonical_smiles"].notna()]
steps.append(("has a structure", len(acts)))
acts["group"] = acts["assay_description"].map(chembl.assay_group)
for g in ["agonist", "antagonist", "unclear"]:
    steps.append((f"  assay group: {g}", int((acts["group"] == g).sum())))
print(pd.DataFrame(steps, columns=["step", "activities"]).to_string(index=False))

# %% [markdown]
# ### Manual look: 20 random assay descriptions per group (seed 0)

# %%
for g in ["agonist", "antagonist", "unclear"]:
    descriptions = acts.loc[acts["group"] == g, "assay_description"].drop_duplicates()
    print(f"\n--- {g}: {len(descriptions)} distinct descriptions, 20 shown ---")
    for d in descriptions.sample(min(20, len(descriptions)), random_state=0):
        print("  *", d)

# %% [markdown]
# ## 10A. Step 2: one value per molecule, cleaning, Tox21 overlap

# %%
per_mol = (acts.groupby(["group", "molecule_chembl_id"]).agg(smiles=("canonical_smiles", "first"), median_nM=("value", "median"),
                                                              n_activities=("value", "size")).reset_index())
per_mol["active"] = per_mol["median_nM"] <= config.CHEMBL_ACTIVE_NM
cleaned = per_mol["smiles"].map(clean_smiles)
per_mol["smiles_clean"], per_mol["clean_reason"] = [c[0] for c in cleaned], [c[1] for c in cleaned]
rows = []
for g in ["agonist", "antagonist", "unclear"]:
    d = per_mol[per_mol["group"] == g]
    act = d[d["active"]]
    ok = act[act["smiles_clean"].notna()].drop_duplicates(["smiles_clean"])
    overlap = ok["smiles_clean"].isin(tox21_info.index)
    rows.append({"group": g, "molecules": len(d), "active (<= 10000 nM)": len(act), "failed cleaning": int(act["smiles_clean"].isna().sum()),
                 "after cleaning, unique": len(ok), "removed as Tox21 overlap": int(overlap.sum()), "remaining actives": int((~overlap).sum())})
print(pd.DataFrame(rows).to_string(index=False))
overlap_detail = per_mol[per_mol["active"] & per_mol["smiles_clean"].isin(tox21_info.index)]
print("\nRemoved as Tox21 overlap, by Tox21 split and real NR-AhR label (rows = molecule x group):")
print(overlap_detail.assign(split=overlap_detail["smiles_clean"].map(tox21_info["split"]),
                            nr_ahr=overlap_detail["smiles_clean"].map(tox21_info[config.TARGET])).groupby(["group", "split"], dropna=False).size())
actives = per_mol[per_mol["active"] & per_mol["smiles_clean"].notna() & ~per_mol["smiles_clean"].isin(tox21_info.index)].copy()
actives = actives.drop_duplicates(["group", "smiles_clean"])
ahr_molecules = set(pd.DataFrame(chembl.fetch_all("activity", {"target_chembl_id": config.AHR_TARGET_ID}, "ahr_activities", "activities"))["molecule_chembl_id"])

# %% [markdown]
# ## 10A. Step 3: decoys
# Pool: random pages of ChEMBL activities with a measured potency, any target. Remove every molecule that has any AhR activity,
# every Tox21 molecule and every molecule that fails cleaning. 5 decoys per active, matched on heavy-atom count (+/-3) and aromatic ring
# count (+/-1), seed 0, no decoy used twice within a group.

# %%
pool_raw = pd.DataFrame(chembl.sample_activity_pool(config.DECOY_POOL_PAGES, config.DECOY_SEED))
pool_steps = [("activities in the pool", len(pool_raw))]
pool_raw = pool_raw[pool_raw["target_chembl_id"] != config.AHR_TARGET_ID]
pool_steps.append(("not on the AhR target", len(pool_raw)))
pool = pool_raw.drop_duplicates("molecule_chembl_id")
pool = pool[pool["canonical_smiles"].notna() & ~pool["molecule_chembl_id"].isin(ahr_molecules)]
pool_steps.append(("unique molecules, no AhR activity, with a structure", len(pool)))
cleaned = pool["canonical_smiles"].map(clean_smiles)
pool = pool.assign(smiles_clean=[c[0] for c in cleaned])
pool = pool[pool["smiles_clean"].notna()].drop_duplicates("smiles_clean")
pool_steps.append(("after cleaning, unique", len(pool)))
pool = pool[~pool["smiles_clean"].isin(tox21_info.index)]
pool_steps.append(("not in Tox21 (decoy pool)", len(pool)))


def size_features(smiles_series):
    mols = [Chem.MolFromSmiles(s) for s in smiles_series]
    return [m.GetNumHeavyAtoms() for m in mols], [rdMolDescriptors.CalcNumAromaticRings(m) for m in mols]


pool["heavy"], pool["arom"] = size_features(pool["smiles_clean"])
actives["heavy"], actives["arom"] = size_features(actives["smiles_clean"])
print(pd.DataFrame(pool_steps, columns=["step", "count"]).to_string(index=False))


def match_decoys(group_actives, pool, seed):
    """5 decoys per active (fewer only if the pool has no more matches). Returns decoy rows and the shortfall count."""
    rng, used, picked, short = np.random.default_rng(seed), set(), [], 0
    for i in rng.permutation(len(group_actives)):
        a = group_actives.iloc[i]
        ok = pool[((pool["heavy"] - a["heavy"]).abs() <= config.DECOY_HEAVY_ATOM_TOLERANCE)
                  & ((pool["arom"] - a["arom"]).abs() <= config.DECOY_AROMATIC_RING_TOLERANCE) & ~pool.index.isin(used)]
        take = rng.choice(ok.index.to_numpy(), size=min(config.DECOYS_PER_ACTIVE, len(ok)), replace=False)
        short += config.DECOYS_PER_ACTIVE - len(take)
        used.update(take)
        picked.append(pool.loc[take].assign(matched_to=a["molecule_chembl_id"]))
    return pd.concat(picked), short


decoys = {}
for g in ["agonist", "antagonist"]:
    decoys[g], short = match_decoys(actives[actives["group"] == g], pool, config.DECOY_SEED)
    n_act = int((actives["group"] == g).sum())
    print(f"{g}: {n_act} actives, {len(decoys[g])} decoys (wanted {config.DECOYS_PER_ACTIVE * n_act}, shortfall {short})")

# %% [markdown]
# ## 10A. Step 4: score everything (frozen model, no key atoms needed here)

# %%
to_score = pd.concat([actives[actives["group"].isin(["agonist", "antagonist"])]["smiles_clean"]] + [d["smiles_clean"] for d in decoys.values()]).unique()
scored = screen_smiles(list(to_score), with_key_atoms=False).drop_duplicates("smiles_input").set_index("smiles_input")
print(f"Scored {len(scored)} unique molecules; failures at scoring: {int(scored['score'].isna().sum())}")
table = pd.concat([actives[actives["group"].isin(["agonist", "antagonist"])].assign(role="active"),
                   *[d.assign(group=g, role="decoy") for g, d in decoys.items()]])
cols = ["score"] + [f"p_seed{s}" for s in SEEDS] + ["epistemic", "conformal_set", "similarity", "in_domain"]
table = pd.concat([table.reset_index(drop=True), scored.loc[table["smiles_clean"], cols].reset_index(drop=True)], axis=1)
table = table[["group", "role", "molecule_chembl_id", "smiles_clean", "median_nM", "n_activities", "matched_to", "heavy", "arom"] + cols]
table.to_csv(config.CHEMBL_AHR_SCREEN, index=False)
print(f"Saved {config.CHEMBL_AHR_SCREEN} ({len(table)} rows)")

# %% [markdown]
# ## 10A. Step 5: validation reference from the stored validation predictions (same threshold, same cut)

# %%
val_rows = pd.read_csv(str(config.HYBRID_PRED).format(seed=0))[["mol_id", "y_true"]]
val_P = np.array([pd.read_csv(str(config.HYBRID_PRED).format(seed=s)).set_index("mol_id").loc[val_rows["mol_id"], "y_prob"].to_numpy() for s in SEEDS])
val_y, val_p = val_rows["y_true"].to_numpy().astype(int), val_P.mean(axis=0)
morgan = np.load(config.MORGAN_NPZ, allow_pickle=True)
row_of = {m: i for i, m in enumerate(morgan["mol_id"])}
val_sim = nearest_train_similarity(morgan["fp"][[row_of[m] for m in val_rows["mol_id"]]], train_fingerprints())
val_sets = np.array(set_names(predict_sets(val_p, conformal_thresholds())))
print(f"Validation: {len(val_y)} molecules, {val_y.sum()} positives")

# %% [markdown]
# ## 10A. Step 6: metrics (95% bootstrap intervals over molecules, 1000 resamples, seed 42)

# %%
recall_fn = lambda y, p: (p[y == 1] >= T).mean()
fpr_fn = lambda y, p: (p[y == 0] >= T).mean()
auc_fn = lambda y, p: roc_auc_score(y, p)


def ci(fn, y, p):
    low, high = bootstrap_interval(fn, config.N_BOOTSTRAP, config.SEED, y, p)
    return f"{fn(y, p):.3f} ({low:.3f} to {high:.3f})"


def summary_row(name, y, p, sim, sets):
    pos = y == 1
    return {"set": name, "actives": int(pos.sum()), "decoys": int((~pos).sum()), "ROC-AUC": ci(auc_fn, y, p),
            f"recall at {T:.3f}": ci(recall_fn, y, p), f"false-positive rate at {T:.3f}": ci(fpr_fn, y, p),
            "actives in domain": f"{(sim[pos] >= config.SIMILARITY_MIN).mean():.1%}", "decoys in domain": f"{(sim[~pos] >= config.SIMILARITY_MIN).mean():.1%}",
            "recall in domain": f"{(p[pos & (sim >= config.SIMILARITY_MIN)] >= T).mean():.3f} (n={int((pos & (sim >= config.SIMILARITY_MIN)).sum())})",
            "recall out of domain": f"{(p[pos & (sim < config.SIMILARITY_MIN)] >= T).mean():.3f} (n={int((pos & (sim < config.SIMILARITY_MIN)).sum())})"}


metric_rows, set_rows = [summary_row("validation (Tox21 NR-AhR)", val_y, val_p, val_sim, val_sets)], []
set_rows.append({"set": "validation actives", **pd.Series(val_sets[val_y == 1]).value_counts(normalize=True).round(3).to_dict()})
set_rows.append({"set": "validation inactives", **pd.Series(val_sets[val_y == 0]).value_counts(normalize=True).round(3).to_dict()})
for g in ["agonist", "antagonist"]:
    d = table[table["group"] == g]
    y, p, sim, sets = (d["role"] == "active").to_numpy().astype(int), d["score"].to_numpy(), d["similarity"].to_numpy(), d["conformal_set"].to_numpy()
    metric_rows.append(summary_row(f"ChEMBL {g}s vs decoys", y, p, sim, sets))
    set_rows.append({"set": f"ChEMBL {g} actives", **pd.Series(sets[y == 1]).value_counts(normalize=True).round(3).to_dict()})
    set_rows.append({"set": f"{g} decoys", **pd.Series(sets[y == 0]).value_counts(normalize=True).round(3).to_dict()})
pd.set_option("display.width", 250, "display.max_columns", 30)
print(pd.DataFrame(metric_rows).T.to_string(header=False))
print("\nConformal set breakdown (share of molecules):")
print(pd.DataFrame(set_rows).fillna(0).to_string(index=False))
print("\nValidation ROC-AUC uses the stored validation predictions of the same frozen model.")

# %% [markdown]
# ### Figure 10a_roc.png

# %%
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for g, colour in [("agonist", AGONIST_COLOUR), ("antagonist", ANTAGONIST_COLOUR)]:
    d = table[table["group"] == g]
    y, p = (d["role"] == "active").to_numpy().astype(int), d["score"].to_numpy()
    fpr, tpr, _ = roc_curve(y, p)
    low, high = bootstrap_interval(auc_fn, config.N_BOOTSTRAP, config.SEED, y, p)
    ax.plot(fpr, tpr, color=colour, label=f"{g}s (AUC {roc_auc_score(y, p):.2f}, {low:.2f} to {high:.2f}; {y.sum()} actives)")
ax.plot([0, 1], [0, 1], color="grey", linestyle=":", label="chance")
ax.set_xlabel("False-positive rate (ChEMBL decoys)")
ax.set_ylabel("True-positive rate (ChEMBL AhR actives)")
ax.set_title("Frozen model on ChEMBL AhR actives vs matched decoys")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(config.FIGURES / "10a_roc.png", dpi=150)
plt.show()

# %% [markdown]
# ## 10B. Approved drugs (ChEMBL max_phase 4, small molecules)
# Seen = canonical SMILES in the cleaned Tox21 table (train, val or test). Headline numbers are for unseen drugs only.

# %%
drug_records = chembl.fetch_all("molecule", {"max_phase": 4, "molecule_type": "Small molecule"}, "approved_drugs", "molecules")
drugs = pd.DataFrame([{"molecule_chembl_id": r["molecule_chembl_id"], "name": r["pref_name"],
                       "smiles": (r.get("molecule_structures") or {}).get("canonical_smiles")} for r in drug_records])
d_steps = [("approved small molecules (max_phase 4)", len(drugs))]
drugs = drugs[drugs["smiles"].notna()]
d_steps.append(("with a structure", len(drugs)))
cleaned = drugs["smiles"].map(clean_smiles)
drugs = drugs.assign(smiles_clean=[c[0] for c in cleaned], clean_reason=[c[1] for c in cleaned])
drugs = drugs[drugs["smiles_clean"].notna()]
d_steps.append(("after cleaning", len(drugs)))
drugs = drugs.sort_values(["smiles_clean", "name"], na_position="last").drop_duplicates("smiles_clean")
d_steps.append(("unique canonical SMILES", len(drugs)))
drugs["seen"] = drugs["smiles_clean"].isin(tox21_info.index)
drugs["tox21_split"] = drugs["smiles_clean"].map(tox21_info["split"])
drugs["nr_ahr_label"] = drugs["smiles_clean"].map(tox21_info[config.TARGET])
print(pd.DataFrame(d_steps, columns=["step", "count"]).to_string(index=False))
print(f"seen (in Tox21): {int(drugs['seen'].sum())} | unseen: {int((~drugs['seen']).sum())}")
print(drugs[drugs["seen"]].groupby("tox21_split").agg(n=("seen", "size"), with_label=("nr_ahr_label", "count"), actives=("nr_ahr_label", "sum")))

# %%
drug_scored = screen_smiles(drugs["smiles_clean"].tolist(), with_key_atoms=True).drop_duplicates("smiles_input").set_index("smiles_input")
drugs = pd.concat([drugs.reset_index(drop=True), drug_scored.loc[drugs["smiles_clean"], ["score"] + [f"p_seed{s}" for s in SEEDS] +
                                                                  ["epistemic", "conformal_set", "similarity", "in_domain", "key_atoms"]].reset_index(drop=True)], axis=1)
drugs["rank_unseen"] = np.nan
unseen = drugs[~drugs["seen"]].sort_values("score", ascending=False)
drugs.loc[unseen.index, "rank_unseen"] = np.arange(1, len(unseen) + 1)
drugs.to_csv(config.DRUG_SCREEN, index=False)
print(f"Saved {config.DRUG_SCREEN} ({len(drugs)} rows)")

# %% [markdown]
# ### Seen drugs: agreement with the real Tox21 NR-AhR labels (sanity check; train drugs were used for fitting)

# %%
seen = drugs[drugs["seen"] & drugs["nr_ahr_label"].notna()]
for split, d in [("all seen", seen)] + list(seen.groupby("tox21_split")):
    y, p = d["nr_ahr_label"].to_numpy().astype(int), d["score"].to_numpy()
    agree = ((p >= T).astype(int) == y).mean()
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
    print(f"{split}: n={len(d)}, real actives {y.sum()}, agreement at {T:.3f} {agree:.1%}, recall {(p[y == 1] >= T).mean():.2f}, "
          f"false-positive rate {(p[y == 0] >= T).mean():.2f}, ROC-AUC {auc:.3f}")
print(f"Seen drugs without an NR-AhR label in Tox21: {int((drugs['seen'] & drugs['nr_ahr_label'].isna()).sum())}")

# %% [markdown]
# ### Unseen drugs: headline numbers (hypotheses, not findings)

# %%
u = drugs[~drugs["seen"]]
print(f"Unseen drugs: {len(u)}")
print(f"Score at or above {T:.3f}: {int((u['score'] >= T).sum())} ({(u['score'] >= T).mean():.1%}); at or above 0.5: {int((u['score'] >= 0.5).sum())} ({(u['score'] >= 0.5).mean():.1%})")
print("Conformal sets:", u["conformal_set"].value_counts().to_dict())
print(f"In domain (similarity >= {config.SIMILARITY_MIN}): {int(u['in_domain'].sum())} ({u['in_domain'].mean():.1%})")
print("Share at or above the threshold, in domain vs out of domain:",
      {str(k): f"{(g['score'] >= T).mean():.1%} (n={len(g)})" for k, g in u.groupby("in_domain")})
top20 = u.sort_values("score", ascending=False).head(20)
print(top20[["rank_unseen", "name", "molecule_chembl_id", "score", "similarity", "in_domain", "conformal_set", "key_atoms"]].round(3).to_string(index=False))

# %% [markdown]
# ### Figure 10b_top_drugs.png (RDKit grid, key atoms highlighted)

# %%
mols, legends, highlights = [], [], []
for _, r in top20.iterrows():
    mols.append(heavy_atom_mol(r["smiles_clean"]))
    highlights.append([int(x.split(":")[0]) for x in r["key_atoms"].split()])
    flag = "in domain" if r["in_domain"] else "out of domain"
    legends.append(f"{int(r['rank_unseen'])}. {r['name'] or r['molecule_chembl_id']}\nscore {r['score']:.2f} | sim {r['similarity']:.2f} {flag} | {r['conformal_set']}")
img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(400, 320), legends=legends, highlightAtomLists=highlights, returnPNG=False)
img.save(config.FIGURES / "10b_top_drugs.png")
img

# %% [markdown]
# ### Sanity set (from general knowledge; verify against a review before use)

# %%
rows = []
for name in config.SANITY_DRUGS:
    d = drugs[drugs["name"].fillna("").str.lower() == name]
    if d.empty:
        rows.append({"drug": name, "status": "not found in the approved set (by name)"})
        continue
    r = d.iloc[0]
    n_higher = int((u["score"] > r["score"]).sum())
    rows.append({"drug": name, "status": "seen" if r["seen"] else "unseen", "tox21_split": r["tox21_split"], "real NR-AhR label": r["nr_ahr_label"],
                 "score": round(r["score"], 3), "similarity": round(r["similarity"], 2), "in_domain": r["in_domain"], "conformal_set": r["conformal_set"],
                 "rank among unseen": f"{int(r['rank_unseen'])} of {len(u)}" if not r["seen"] else f"would be {n_higher + 1} of {len(u)}"})
sanity = pd.DataFrame(rows)
print(sanity.to_string(index=False))
unseen_sanity = sanity[sanity["status"] == "unseen"]
print(f"\nSanity drugs unseen: {len(unseen_sanity)}; at or above {T:.3f}: {int((unseen_sanity['score'] >= T).sum())}. "
      f"Share of all unseen drugs at or above the threshold: {(u['score'] >= T).mean():.1%}")

# %% [markdown]
# ## Descriptive only: similarity and epistemic uncertainty next to the Tox21 test values (no tests)

# %%
test_pred = pd.read_csv(config.TEST_PRED_HYBRID)
chembl_actives = table[table["role"] == "active"].drop_duplicates("smiles_clean")
desc = pd.DataFrame({
    "Tox21 test": [len(test_pred), test_pred["similarity"].median(), test_pred["epistemic"].median(), (test_pred["similarity"] >= config.SIMILARITY_MIN).mean()],
    "ChEMBL AhR actives (agonist + antagonist, unique)": [len(chembl_actives), chembl_actives["similarity"].median(), chembl_actives["epistemic"].median(), (chembl_actives["similarity"] >= config.SIMILARITY_MIN).mean()],
    "unseen approved drugs": [len(u), u["similarity"].median(), u["epistemic"].median(), u["in_domain"].mean()]},
    index=["molecules", "median nearest-train similarity", "median epistemic uncertainty", "share in domain"])
print(desc.round(4).to_string())

# %% [markdown]
# ## 10C. `src/screen.py` reproduces the stored test predictions
# Input: the RAW SMILES of the 619 test molecules from data/raw/tox21.csv. PASS if the maximum absolute difference of p_ensemble
# against reports/test_pred_hybrid.csv is below 1e-3. Molecules removed by cleaning are listed.

# %%
raw = pd.read_csv(config.RAW_CSV).set_index("mol_id")
stored = pd.read_csv(config.TEST_PRED_HYBRID)
check = screen_smiles(raw.loc[stored["mol_id"], "smiles"].tolist(), with_key_atoms=True)
check.insert(0, "mol_id", stored["mol_id"].to_numpy())
removed = check[check["score"].isna()]
print(f"Test molecules: {len(check)} | removed by cleaning: {len(removed)}")
if len(removed):
    print(removed[["mol_id", "smiles_input", "clean_reason"]].to_string(index=False))
both = check["score"].notna()
diff = (check.loc[both, "score"].to_numpy() - stored.loc[both.to_numpy(), "p_ensemble"].to_numpy())
member_diff = np.abs(check.loc[both, [f"p_seed{s}" for s in SEEDS]].to_numpy() - stored.loc[both.to_numpy(), [f"p_seed{s}" for s in SEEDS]].to_numpy()).max()
sim_diff = np.abs(check.loc[both, "similarity"].to_numpy() - stored.loc[both.to_numpy(), "similarity"].to_numpy()).max()
epi_diff = np.abs(check.loc[both, "epistemic"].to_numpy() - stored.loc[both.to_numpy(), "epistemic"].to_numpy()).max()
print(f"Compared {int(both.sum())} molecules. Max abs difference: p_ensemble {np.abs(diff).max():.2e}, members {member_diff:.2e}, "
      f"similarity {sim_diff:.2e}, epistemic {epi_diff:.2e}")
print(f"10C check (max abs difference < {config.SCREEN_CHECK_TOLERANCE}): {'PASS' if np.abs(diff).max() < config.SCREEN_CHECK_TOLERANCE else 'FAIL'}")
print(check.sort_values("score", ascending=False).head(5)[["mol_id", "score", "in_domain", "conformal_set", "key_atoms"]].round(3).to_string(index=False))

# %% [markdown]
# ## Frozen files re-check

# %%
lines = [l.split(" *") for l in open(config.FROZEN_HASHES).read().splitlines() if l.strip()]
changed = [name for digest, name in lines if hashlib.sha256(open(config.ROOT / name, "rb").read()).hexdigest() != digest]
print(f"Frozen files checked: {len(lines)}. Result: {'MATCH' if not changed else 'CHANGED: ' + ', '.join(changed)}")

# %% [markdown]
# ## Findings (plain sentences; all numbers are in the outputs above)
# - **Setup.** ChEMBL_37 (2026-05-01), target CHEMBL3201 (human aryl hydrocarbon receptor). 482 of 1393 activities pass the type, relation, unit and value filters. By assay description they split into 173 agonist, 107 antagonist and 202 unclear activities. After taking the median per molecule, cleaning and removing Tox21 overlap, there are 101 agonist and 79 antagonist actives (180 molecules, none in both groups). 9 molecule-group rows were removed as Tox21 overlap (agonist 6, antagonist 1, unclear 2). Decoys: 505 and 395, 5 per active, no shortfall, from a random pool of 22,892 ChEMBL molecules.
# - **Grouping rule clarification (before any model score).** The first version matched keywords as substrings, so "antagonist" counted as "agonist" and almost every antagonist assay became "unclear" (2 antagonist activities, 0 antagonist actives left). The code now matches at the start of a word, and when antagonist words appear the group is antagonist (these descriptions say "inhibition of TCDD-induced receptor activation"). The keyword lists, the activity filters and the decoy rules did not change. This was decided after reading assay descriptions only.
# - **Written expectation 1 (agonists do better than antagonists): not met.** ROC-AUC against decoys is 0.613 (0.563 to 0.659) for agonists and 0.739 (0.683 to 0.794) for antagonists, against 0.908 on validation. The antagonist set separates better. The reason is untested.
# - **Recall is high, but so is the false-positive rate.** At 0.248, recall is 0.960 (agonists) and 0.924 (antagonists), but 0.717 and 0.668 of the decoys are also above the threshold (validation: recall 0.701, false-positive rate 0.100). Ranking is weak and the threshold flags most matched decoys. Decoys were matched on aromatic ring count, which was among the top single descriptors in Stage 4 (untested whether this explains the result). Conformal sets do not separate the groups either: {positive} for 96.0% of agonist actives and 71.7% of their decoys.
# - **Written expectation 2 (recall lower for low-similarity actives): not met.** Recall in domain / out of domain is 0.950 (n=20) / 0.963 (n=81) for agonists and 1.000 (n=4) / 0.920 (n=75) for antagonists. Few actives are in domain (19.8% and 5.1%), so these intervals are wide.
# - **Shift (descriptive, no tests).** Median nearest-train similarity: Tox21 test 0.49, ChEMBL actives 0.29, unseen drugs 0.45. Median epistemic uncertainty: 0.0010, 0.0047, 0.0035. Share in domain: 70.4%, 13.3%, 57.8%. Epistemic uncertainty is larger on shifted molecules. Whether it flags the errors is not tested here.
# - **10B approved drugs.** 3,475 small molecules with max_phase 4 give 2,165 unique cleaned structures: 1,062 seen in Tox21 (833 train, 117 val, 112 test, all with an NR-AhR label) and 1,103 unseen. Seen drugs agree with the real label for 85.9% (train 87.9%, val 83.8%, test 73.2%); on the 112 test drugs (9 actives) ROC-AUC is 0.640, so this is only a sanity check. Of the unseen drugs, 245 (22.2%) are at or above 0.248 (conformal {positive}), 247 are {both} and 611 {negative}; 95 are at or above 0.5. Above the threshold: 16.9% of in-domain and 29.5% of out-of-domain drugs. The top 20 are hypotheses, not findings. Four pairs are near-duplicates (a parent and its F-18 or iodide or enantiomer form), because the plan removes duplicates by canonical SMILES only and the model has no stereochemistry input.
# - **Sanity set (unverified list, from general knowledge).** Unseen: omeprazole 0.699 (rank 13 of 1103), lansoprazole 0.514 (87), primaquine 0.653 (31), carbidopa 0.203 (280, set {both}). Seen: leflunomide (train, real label 1) 0.277, flutamide (train, label 0) 0.109, nimodipine (val, label 1) 0.230, which is below the threshold. Tranilast is not in the max_phase 4 set by name. 3 of the 4 unseen sanity drugs are above 0.248; 22.2% of all unseen drugs are. Four drugs cannot show a pattern.
# - **10C.** `src/screen.py` on the RAW SMILES of the 619 test molecules: 0 removed by cleaning, max abs difference in p_ensemble 6.99e-08 (members 8.95e-08, similarity 2.95e-08, epistemic 1.39e-07). PASS (limit 1e-3).
# - **Frozen files.** `reports/frozen_hashes.txt` re-checked after the run: 13 files, MATCH.
# - **Limits.** ChEMBL actives mix binding, reporter and yeast assays, species and cell lines. The agonist/antagonist split rests on keywords and is noisy. Decoys may include untested AhR actives. Only positives are known for AhR (no confirmed inactives), so false-positive rates against decoys are approximate. The decoy pool is a random sample of 40,000 ChEMBL activities. The drug sanity list is unverified. Predictions for drugs are hypotheses about the model, not statements about toxicity or biology.

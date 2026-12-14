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
# # Stage 11B: Counterfactuals (validation only)
# Which small, valid edits of a molecule flip the hybrid ensemble prediction? Edit types, search, success and plausibility rules are
# fixed in PLAN (not tuned). A counterfactual explains the model, not the biology. Only validation molecules are used; the test set
# is not loaded (the dataset lookup in step 8 excludes test rows).

# %%
import sys
import time
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.counterfactual import (best_counterfactual, n_edit_attempts, search, success_mask, train_fingerprints)
from src.data import clean_smiles
from src.features import morgan_fp
from src.predict import predict_other_models, predict_smiles
from src.uq import bootstrap_interval, nearest_train_similarity

T, SEEDS = config.get_decision_t(), config.FINAL_SEEDS
MEMBERS = [f"p_seed{s}" for s in SEEDS]
print(f"DECISION_T = {T:.4f} (class-conditional conformal negative threshold, alpha 0.1)")

# %% [markdown]
# ## 1. Check: predict_smiles reproduces the stored validation ensemble
# Raw SMILES of all validation molecules go through cleaning, descriptors, graphs and the 5 hybrid models. PASS needs a maximum
# absolute difference below 1e-3 against the stored ensemble probabilities.

# %%
clean = pd.read_csv(config.PROCESSED_CSV).set_index("mol_id")
split = pd.read_csv(config.SPLIT_CSV)
target = pd.read_csv(config.TARGET_CSV).set_index("mol_id")
val_ids = split.loc[split["split"] == "val", "mol_id"].tolist()
y_val = target.loc[val_ids, "label"].to_numpy().astype(int)

raw_check = predict_smiles(clean.loc[val_ids, "original_smiles"].tolist())
stored = np.mean([pd.read_csv(str(config.HYBRID_PRED).format(seed=s)).set_index("mol_id").loc[val_ids, "y_prob"].to_numpy() for s in SEEDS], axis=0)
diff = np.abs(raw_check["p_ensemble"].to_numpy() - stored)
print(f"{len(val_ids)} validation molecules; failed cleaning: {raw_check['p_ensemble'].isna().sum()}; max abs difference {np.nanmax(diff):.2e}; "
      f"count above 1e-3: {(diff > config.PREDICT_CHECK_TOLERANCE).sum()}")
assert np.nanmax(diff) < config.PREDICT_CHECK_TOLERANCE, "FAIL: predict_smiles does not reproduce the stored predictions"
print("PASS")

# %% [markdown]
# ## 2. Start molecules
# Direction to_inactive: all validation molecules with ensemble p >= 0.5. Direction to_active: 60 validation molecules with
# p <= 0.1, drawn at random (seed 0). The probabilities of the originals are recomputed with predict_smiles (same pipeline as the
# candidates). Plausibility threshold: 25th percentile of the nearest-train Tanimoto over all validation molecules.

# %%
val_smiles = target.loc[val_ids, "smiles"].tolist()
original = predict_smiles(val_smiles)
p0 = original["p_ensemble"].to_numpy()
active_idx = np.where(p0 >= 0.5)[0]
inactive_pool = np.where(p0 <= config.CF_NEGATIVE_MAX_P)[0]
inactive_idx = np.sort(np.random.default_rng(0).choice(inactive_pool, config.CF_N_RANDOM_NEGATIVES, replace=False))
print(f"to_inactive group: {len(active_idx)} molecules with p >= 0.5, of which {int(y_val[active_idx].sum())} are among the {y_val.sum()} validation positives "
      f"(positive rate {y_val[active_idx].mean():.2f}).")
print(f"to_active group: {len(inactive_idx)} random molecules of the {len(inactive_pool)} with p <= {config.CF_NEGATIVE_MAX_P} "
      f"(positives among them: {int(y_val[inactive_idx].sum())}).")

val_similarity = nearest_train_similarity(morgan_fp(val_smiles), train_fingerprints())
THRESHOLD = float(np.percentile(val_similarity, config.CF_PLAUSIBLE_PERCENTILE))
print(f"Plausibility threshold (25th percentile of nearest-train similarity over {len(val_ids)} val molecules): {THRESHOLD:.3f}")
starts = ([(i, "to_inactive") for i in active_idx] + [(i, "to_active") for i in inactive_idx])

# %% [markdown]
# ## 3. Search
# Level 1: all valid single edits. Level 2: single edits of the 20 best level-1 candidates. Every candidate is scored with the
# hybrid ensemble.

# %%
frames, attempts, valid_l1 = [], {}, {}
begin = time.time()
for n, (i, direction) in enumerate(starts, 1):
    found = search(val_smiles[i], direction)
    found.insert(0, "mol_id", val_ids[i])
    found.insert(1, "direction", direction)
    frames.append(found)
    attempts[val_ids[i]] = n_edit_attempts(val_smiles[i])
    valid_l1[val_ids[i]] = int((found["n_edits"] == 1).sum())
    if n % 20 == 0:
        print(f"  {n}/{len(starts)} molecules, {time.time() - begin:.0f} s")
candidates = pd.concat(frames, ignore_index=True)
candidates["success"] = np.concatenate([success_mask(f, f["direction"].iloc[0]) for f in frames])
candidates["plausible"] = candidates["nearest_train"] >= THRESHOLD
per_molecule = candidates.groupby("mol_id").size()
print(f"\nCandidates per molecule: median {per_molecule.median():.0f}, range {per_molecule.min()} to {per_molecule.max()} (total {len(candidates)})")
n_attempt, n_valid = sum(attempts.values()), sum(valid_l1.values())
print(f"Level-1 edits: {n_attempt} attempted, {n_valid} valid and unique ({n_valid / n_attempt:.1%}); "
      f"valid level-1 edits per molecule: median {np.median(list(valid_l1.values())):.0f}, range {min(valid_l1.values())} to {max(valid_l1.values())}")

# %% [markdown]
# ## 4. Results per direction
# Success at any level, at 1 edit (level 1), at 2 edits (level 2), and successful AND plausible; then the best counterfactuals.

# %%
best_rows = {}
summary = []
for direction in ["to_inactive", "to_active"]:
    mols = [val_ids[i] for i, d in starts if d == direction]
    n = len(mols)
    shares, best = {}, []
    for m in mols:
        c = candidates[candidates["mol_id"] == m]
        b = best_counterfactual(c, direction, THRESHOLD)
        best_rows[m] = b
        best.append(b)
    sub = candidates[candidates["direction"] == direction]
    def share(mask):
        return sub[mask].mol_id.nunique() / n
    row = {"direction": direction, "molecules": n, "success, any": share(sub["success"]),
           "success at 1 edit": share(sub["success"] & (sub["n_edits"] == 1)),
           "success at 2 edits": share(sub["success"] & (sub["n_edits"] == 2)),
           "success and plausible": sum(b is not None for b in best) / n}
    found = [b for b in best if b is not None]
    row["n best"] = len(found)
    if found:
        tan = np.array([b["tanimoto"] for b in found])
        row.update({"Tanimoto median": np.median(tan), "Tanimoto min": tan.min(), "Tanimoto max": tan.max(),
                    "edits median": np.median([b["n_edits"] for b in found])})
        types = pd.Series([t for b in found for t in b["edit_types"].split("|")]).value_counts().to_dict()
        row["edit types"] = types
    summary.append(row)
table = pd.DataFrame(summary).set_index("direction")
pd.set_option("display.width", 200)
print(table.T.to_string())

# %% [markdown]
# ## 5. Null: success rate of a random single edit
# For each start molecule, the fraction of its valid level-1 edits that succeed; mean over molecules.

# %%
l1 = candidates[candidates["n_edits"] == 1]
null_rate = l1.groupby(["direction", "mol_id"])["success"].mean()
for direction in ["to_inactive", "to_active"]:
    r = null_rate[direction]
    print(f"{direction}: mean success rate of a random single edit {r.mean():.4f} over {len(r)} molecules "
          f"({int((r > 0).sum())} molecules have at least one successful single edit)")

# %% [markdown]
# ## 6. Link to the explanation (to_inactive group)
# Saved ensemble atom scores (8B). Top-3 attributed atoms = the 3 highest scores. For level-1 edits, the success rate of edits that
# touch a top-3 atom (deleted, replaced or the carbon that gets a new group) against edits elsewhere in the same molecule. Paired
# bootstrap (1000 resamples over molecules) of the difference.

# %%
atom_scores = pd.read_csv(config.XAI_ATOM_SCORES_ENSEMBLE)
atom_scores = {m: g.sort_values("atom_idx")["score"].to_numpy() for m, g in atom_scores.groupby("mol_id")}
rows = []
for m in [val_ids[i] for i in active_idx]:
    c = l1[l1["mol_id"] == m]
    top = set(np.argsort(-atom_scores[m])[:config.CF_TOP_ATOMS])
    near = c["first_atom"].isin(top)
    if near.any() and (~near).any():
        rows.append((c.loc[near, "success"].mean(), c.loc[~near, "success"].mean()))
rows = np.array(rows)
d = rows[:, 0] - rows[:, 1]
low, high = bootstrap_interval(np.mean, config.N_BOOTSTRAP, config.SEED, d)
print(f"{len(rows)} molecules with edits both on and off the top-3 atoms. Success rate on top-3 atoms {rows[:, 0].mean():.4f}, elsewhere {rows[:, 1].mean():.4f}; "
      f"difference {d.mean():+.4f} (95% interval {low:+.4f} to {high:+.4f}).")
print("Plain sentence: edits at the top-attributed atoms succeed",
      "more often" if low > 0 else "less often" if high < 0 else "no clearly more or less often", "than edits elsewhere in the same molecule.")

# %% [markdown]
# ## 7. Cross-model check of the best counterfactuals
# Does the plain GNN ensemble (gnn_final_plain seeds 0 to 4) and the unweighted descriptor logistic regression also put the candidate
# on the flipped side of DECISION_T? Baseline: how often do these models put the original molecule on the same side as the hybrid?

# %%
cross = []
for direction in ["to_inactive", "to_active"]:
    mols = [i for i, d in starts if d == direction and best_rows[val_ids[i]] is not None]
    if not mols:
        continue
    orig_g, orig_l = predict_other_models([val_smiles[i] for i in mols])
    cf_g, cf_l = predict_other_models([best_rows[val_ids[i]]["smiles"] for i in mols])
    flip = (lambda p: p < T) if direction == "to_inactive" else (lambda p: p >= T)
    keep = (lambda p: ~flip(p))  # original on the hybrid's side
    cross.append({"direction": direction, "n": len(mols),
                  "GNN agrees (candidate flipped)": flip(cf_g).mean(), "LR agrees (candidate flipped)": flip(cf_l).mean(),
                  "both agree": (flip(cf_g) & flip(cf_l)).mean(),
                  "GNN original same side as hybrid": keep(orig_g).mean(), "LR original same side as hybrid": keep(orig_l).mean(),
                  "both original same side": (keep(orig_g) & keep(orig_l)).mean()})
    for i, a, b in zip(mols, cf_g, cf_l):
        best_rows[val_ids[i]] = best_rows[val_ids[i]].copy()
        best_rows[val_ids[i]]["p_gnn"], best_rows[val_ids[i]]["p_lr"] = a, b
print(pd.DataFrame(cross).set_index("direction").T.round(3).to_string())

# %% [markdown]
# ## 8. Dataset check
# Is the best counterfactual (canonical SMILES) a molecule in the cleaned NR-AhR table? Only train and validation rows are searched:
# test rows are excluded so that no test label is looked at. The real label agrees with the flip if it is 0 (to_inactive) or 1 (to_active).

# %%
known = target.join(split.set_index("mol_id")["split"])
known = known[known["split"].isin(["train", "val"])]
canon = {clean_smiles(s)[0]: lab for s, lab in zip(known["smiles"], known["label"])}
rows = []
for i, direction in starts:
    b = best_rows[val_ids[i]]
    if b is not None and b["smiles"] in canon:
        rows.append({"mol_id": val_ids[i], "direction": direction, "label": canon[b["smiles"]],
                     "agrees": canon[b["smiles"]] == (0 if direction == "to_inactive" else 1)})
n_best = sum(best_rows[val_ids[i]] is not None for i, _ in starts)
print(f"{len(rows)} of {n_best} best counterfactuals exist in the train/val table (labels: {[r['label'] for r in rows]}); "
      f"real label agrees with the flip in {sum(r['agrees'] for r in rows)} of {len(rows)}.")

# %% [markdown]
# ## 9. Figures
# Six successful to_inactive pairs drawn at random (seed 0), no cherry-picking, plus up to two to_inactive molecules without a
# successful plausible counterfactual (original and the lowest-p candidate found).

# %%
rng = np.random.default_rng(0)
won = [i for i, d in starts if d == "to_inactive" and best_rows[val_ids[i]] is not None]
lost = [i for i, d in starts if d == "to_inactive" and best_rows[val_ids[i]] is None]
mols, legends = [], []
for i in rng.choice(won, min(6, len(won)), replace=False) if won else []:
    b = best_rows[val_ids[i]]
    mols += [Chem.MolFromSmiles(val_smiles[i]), Chem.MolFromSmiles(b["smiles"])]
    legends += [f"{val_ids[i]} original, p = {p0[i]:.2f}", f"counterfactual ({b['edit_types'].replace('|', ' + ')}), p = {b['p_ensemble']:.2f}, Tanimoto {b['tanimoto']:.2f}"]
for i in rng.choice(lost, min(2, len(lost)), replace=False) if lost else []:
    c = candidates[candidates["mol_id"] == val_ids[i]].sort_values("p_ensemble").iloc[0]
    mols += [Chem.MolFromSmiles(val_smiles[i]), Chem.MolFromSmiles(c["smiles"])]
    legends += [f"{val_ids[i]} original (failed), p = {p0[i]:.2f}", f"closest attempt, p = {c['p_ensemble']:.2f}, Tanimoto {c['tanimoto']:.2f}"]
if mols:
    image = Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(380, 280), legends=legends, returnPNG=False)
    image.save(config.FIGURES / "11b_examples.png")
    plt.figure(figsize=(9, 3.2 * len(mols) / 4))
    plt.imshow(image)
    plt.axis("off")
    plt.show()
print(f"{len(won)} successful to_inactive best counterfactuals, {len(lost)} to_inactive molecules without one; {len(mols) // 2} pairs drawn.")

# %%
fig, ax = plt.subplots(figsize=(6, 3.8))
for direction, colour in [("to_inactive", "#4C78A8"), ("to_active", "#E45756")]:
    values = [best_rows[val_ids[i]]["tanimoto"] for i, d in starts if d == direction and best_rows[val_ids[i]] is not None]
    if values:
        ax.hist(values, bins=np.linspace(0, 1, 21), alpha=0.7, color=colour, label=f"{direction} (n = {len(values)})")
ax.set(xlabel="Tanimoto similarity to the original", ylabel="best counterfactuals", title="Similarity of the best counterfactuals")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "11b_similarity.png", dpi=130)
plt.show()

# %% [markdown]
# ## 10. Save

# %%
records = []
for i, direction in starts:
    m, b = val_ids[i], best_rows[val_ids[i]]
    c = candidates[candidates["mol_id"] == m]
    row = {"mol_id": m, "direction": direction, "smiles": val_smiles[i], "label": y_val[i], "p_ensemble": p0[i],
           **{k: original[k].iloc[i] for k in MEMBERS}, "n_candidates": len(c), "n_valid_level1": valid_l1[m],
           "any_success": bool(c["success"].any()), "success_and_plausible": b is not None}
    if b is not None:
        row.update({"cf_smiles": b["smiles"], "cf_n_edits": b["n_edits"], "cf_edit_types": b["edit_types"], "cf_first_atom": b["first_atom"],
                    "cf_p_ensemble": b["p_ensemble"], **{f"cf_{k}": b[k] for k in MEMBERS}, "cf_tanimoto": b["tanimoto"],
                    "cf_nearest_train": b["nearest_train"], "cf_p_gnn": b.get("p_gnn", np.nan), "cf_p_lr": b.get("p_lr", np.nan)})
    records.append(row)
pd.DataFrame(records).to_csv(config.COUNTERFACTUALS_CSV, index=False)
candidates.to_csv(config.CF_CANDIDATES_CSV, index=False)
trials = pd.read_csv(config.TRIALS_CSV)
trials = trials[trials["stage"] != "11B"]
new = pd.DataFrame([{"stage": "11B", "model": f"counterfactual_{r['direction']}",
                     "setting": f"n={r['molecules']};success_any={r['success, any']:.3f};success_plausible={r['success and plausible']:.3f}",
                     "seed": 0} for r in summary])
pd.concat([trials, new], ignore_index=True).to_csv(config.TRIALS_CSV, index=False)
print("Saved", config.COUNTERFACTUALS_CSV.name, "and", config.CF_CANDIDATES_CSV.name, "and 2 rows in trials.csv")

# %% [markdown]
# ## Findings (NR-AhR validation; test not used)
# - **The check passes.** `predict_smiles` on the raw validation SMILES reproduces the stored ensemble (max abs difference 7e-8, none above 1e-3).
#   This needed the pinned environment (numpy 1.26.4, RDKit PyPI wheel 2025.9.4), see PLAN decisions log.
# - **Few flips, as the pre-registered edit list allows.** 41 validation molecules have p >= 0.5 (27 are true positives). Only 10 of
#   them (24%) have any successful counterfactual within 2 edits, 1 (2%) with a single edit, and 7 (17%) have a successful AND plausible one.
#   In the other direction, 4 of 60 random low-p molecules (7%) can be pushed to active (1 at one edit); 2 (3%) plausibly. The edit list was not widened.
# - **Null.** A random valid single edit flips the prediction in 0.2% of the cases for to_inactive (only 1 of 41 molecules has any
#   successful single edit) and 0.03% for to_active. The flips need two edits: the model is hard to move with one small change.
# - **What the counterfactuals look like.** The 9 best counterfactuals (7 + 2) are almost all two atom swaps (12 of 13 edits are swaps), Tanimoto to the
#   original 0.32 to 0.56 (median 0.47) for to_inactive and 0.68 to 0.78 for to_active. They are not minimal: for example two N-to-C swaps turn a urea into a
#   ketone, or two swaps turn a 2-aminothiazole into a thiadiazole. The model can be flipped, but often by changing the core, not by
#   a fine adjustment. Whether such a compound would be inactive is not known.
# - **Explanation link: no support.** Edits that touch the top-3 attributed atoms succeed in 0.0% of the cases against 0.46% elsewhere in
#   the same molecule (24 molecules; difference -0.0046, 95% interval -0.0139 to 0.0000): no clear difference. The attributions do not point to the atoms whose
#   change flips the model (success is too rare to say more).
# - **Cross-model.** For the 7 to_inactive counterfactuals, the logistic regression agrees in 7 of 7 and the plain GNN ensemble in 3 of 7 (0.43; both: 0.43).
#   The baseline is that the GNN puts the original on the same side as the hybrid in 6 of 7 (0.86) and the LR in 7 of 7. So the flips are supported by
#   the descriptor model but only partly by the GNN. For the 2 to_active counterfactuals both agree (2 of 2), but the baseline for the GNN is 1 of 2: too few to conclude.
# - **Dataset check.** None of the 9 best counterfactuals is in the cleaned train/validation table, so no real label can be compared (test rows were
#   excluded from the lookup on purpose). Nothing can be concluded.
# - **Limits.** Counterfactuals explain the model, not the biology. Edits are not checked for synthesis or stability. No ring edits, so some
#   flips cannot be found. Only 7 and 2 best counterfactuals, so all shares are very uncertain. 77 validation positives; the model was selected on validation; the similarity
#   threshold (0.371) comes from validation. Level 2 only expands the 20 best level-1 candidates, so a flip needing two specific edits may be missed.

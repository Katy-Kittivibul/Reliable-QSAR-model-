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
# # Stage 8B: Stability across seeds and chemistry check
# Integrated gradients (as in 8A) for all 5 hybrid models on the validation molecules. Stability: do the seeds highlight the same
# atoms? Chemistry check: is positive attribution enriched on atoms of the pre-registered AhR-ligand substructures
# (list in `src/config.py` and PLAN, fixed before any result)? Validation only, no test set.

# %%
import sys
from itertools import combinations
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.graphs import heavy_atom_mol
from src.metrics import bootstrap_ci, paired_bootstrap_diff
from src.models import Hybrid
from src.uq import bootstrap_interval, decompose, predict_members, tercile_bins, wrong_prediction
from src.xai import (attribute_graphs, draw_attribution, enrichment, pattern_atoms, reinitialised, topk_overlap)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N, SEED = config.N_BOOTSTRAP, config.SEED

# %% [markdown]
# ## 1. Integrated gradients for the 5 seeds

# %%
train_graphs = torch.load(config.graphs_path("train"), weights_only=False)
val_graphs = torch.load(config.graphs_path("val"), weights_only=False)
val_ids = [g.mol_id for g in val_graphs]
y = np.array([int(g.y) for g in val_graphs])
n_atoms = np.array([g.num_nodes for g in val_graphs])
node_dim, edge_dim, desc_dim = train_graphs[0].x.shape[1], train_graphs[0].edge_attr.shape[1], train_graphs[0].desc.shape[1]


def load_hybrid(seed):
    s = config.GNN_CHOSEN
    model = Hybrid(node_dim, edge_dim, desc_dim, hidden=s["hidden"], depth=s["depth"], dropout=s["dropout"],
                   desc_hidden=config.HYBRID_DESC_HIDDEN, **config.HYBRID_CHOSEN).to(device)
    model.load_state_dict(torch.load(str(config.HYBRID_WEIGHTS).format(seed=seed), map_location=device))
    return model.eval()


models = [load_hybrid(seed) for seed in config.FINAL_SEEDS]
by_seed = []  # by_seed[s][i] = atom scores of molecule i from seed s
for seed, model in zip(config.FINAL_SEEDS, models):
    scores_s, _, rel_error = attribute_graphs(model, val_graphs, config.IG_STEPS)
    by_seed.append(scores_s)
    median = np.median(rel_error)
    print(f"seed {seed}: completeness median relative error {median:.4f} -> {'PASS' if median < config.COMPLETENESS_MAX_MEDIAN_ERROR else 'FAIL'}")

ensemble_scores = [np.mean([by_seed[s][i] for s in range(len(models))], axis=0) for i in range(len(val_graphs))]
pd.DataFrame([{"mol_id": val_ids[i], "atom_idx": a, "score": v} for i, sc in enumerate(ensemble_scores) for a, v in enumerate(sc)]
             ).to_csv(config.XAI_ATOM_SCORES_ENSEMBLE, index=False)
print(f"Saved ensemble-mean atom scores to {config.XAI_ATOM_SCORES_ENSEMBLE}")

P = predict_members(models, val_graphs)
p_ens = P.mean(axis=0)
_, _, epistemic = decompose(P)
uncertainty = 0.5 - np.abs(p_ens - 0.5)
wrong = wrong_prediction(y, p_ens)

# %% [markdown]
# ## 2. Stability across seeds
# Per molecule with at least 6 heavy atoms: mean pairwise Spearman of the atom scores over the 10 seed pairs, and mean pairwise
# Jaccard overlap of the top-3 atoms. Random baseline for the Jaccard: random atom scores, average of 100 draws per molecule
# (for the Spearman it is 0).

# %%
PAIRS = list(combinations(range(len(models)), 2))
big = np.where(n_atoms >= config.STABILITY_MIN_ATOMS)[0]


def mean_pairwise(function, per_seed):
    return np.nanmean([function(per_seed[a], per_seed[b]) for a, b in PAIRS])


def spearman_pair(a, b):
    return spearmanr(a, b).correlation


def jaccard_pair(a, b):
    return topk_overlap(a, b, 3)


rng = np.random.default_rng(SEED)
spearman_stab = np.full(len(val_graphs), np.nan)
jaccard_stab = np.full(len(val_graphs), np.nan)
jaccard_random = np.full(len(val_graphs), np.nan)
for i in big:
    per_seed = [by_seed[s][i] for s in range(len(models))]
    spearman_stab[i] = mean_pairwise(spearman_pair, per_seed)
    jaccard_stab[i] = mean_pairwise(jaccard_pair, per_seed)
    jaccard_random[i] = np.mean([mean_pairwise(jaccard_pair, rng.random((len(models), n_atoms[i]))) for _ in range(100)])


def spread(values):
    v = values[np.isfinite(values)]
    return f"median {np.median(v):.3f} (10th to 90th percentile {np.percentile(v, 10):.3f} to {np.percentile(v, 90):.3f}), {len(v)} molecules"


print("Mean pairwise Spearman of atom scores:", spread(spearman_stab))
print("Mean pairwise top-3 Jaccard:          ", spread(jaccard_stab))
print("Random-score top-3 Jaccard (baseline):", spread(jaccard_random))
print("Random baseline Spearman: 0")
more = np.nanmedian(jaccard_stab) > np.nanpercentile(jaccard_random, 90) and np.nanmedian(spearman_stab) > 0
print(f"\nDifferent seeds highlight the same atoms {'more than chance' if more else 'about as often as chance'} but far from fully: "
      f"the median top-3 overlap is {np.nanmedian(jaccard_stab):.2f} against {np.nanmedian(jaccard_random):.2f} for random scores, "
      f"and the median Spearman is {np.nanmedian(spearman_stab):.2f} against 0 (1 would mean identical).")

# %% [markdown]
# ## 3. Stability and confidence
# Stability (mean pairwise Spearman) against the ensemble epistemic uncertainty and against 0.5 - |p - 0.5|.

# %%
ok = big[np.isfinite(spearman_stab[big])]
stab = spearman_stab[ok]
for name, values in [("ensemble epistemic", epistemic[ok]), ("0.5 - |p - 0.5|", uncertainty[ok])]:
    rho = spearmanr(stab, values).correlation
    low, high = bootstrap_interval(lambda a, b: spearmanr(a, b).correlation, N, SEED, stab, values)
    print(f"Spearman of stability with {name}: {rho:+.2f} (95% interval {low:+.2f} to {high:+.2f})")
terciles = tercile_bins(uncertainty[ok], 3)  # 0 = most confident
for b, name in enumerate(["most confident third", "middle third", "least confident third"]):
    print(f"Median stability, {name}: {np.median(stab[terciles == b]):.3f} ({(terciles == b).sum()} molecules)")

# %% [markdown]
# ## 4. Exploratory: does instability detect wrong predictions?
# Instability = 1 - stability. Wrong = ensemble prediction on the wrong side of 0.5. Exploratory, not a claim unless the interval supports it.

# %%
y_ok, w_ok, instability = y[ok], wrong[ok], 1 - stab
print(f"Molecules: {len(ok)}, wrong predictions: {w_ok.sum()}")
for name, score in [("instability", instability), ("0.5 - |p - 0.5|", uncertainty[ok])]:
    low, high = bootstrap_ci(w_ok, score, roc_auc_score, N, SEED)
    print(f"ROC-AUC of {name} for wrong predictions: {roc_auc_score(w_ok, score):.3f} ({low:.3f} to {high:.3f})")
diff, low, high = paired_bootstrap_diff(w_ok, instability, uncertainty[ok], roc_auc_score, N, SEED)
print(f"Instability minus 0.5 - |p - 0.5|: {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f})")
auc_low = bootstrap_ci(w_ok, instability, roc_auc_score, N, SEED)[0]
print("Exploratory result:", "instability detects wrong predictions better than chance" if auc_low > 0.5 else
      "instability does not clearly detect wrong predictions (interval includes 0.5)",
      "and it is " + ("clearly worse than" if high < 0 else "not clearly different from" if low <= 0 else "better than") +
      " the plain probability uncertainty.")

# %% [markdown]
# ## 5. Chemistry check (pre-registered patterns)
# Matched atoms = atoms of any match of the pattern (union). Enrichment = (share of positive attribution on matched atoms) /
# (share of atoms that are matched), using the ensemble-mean atom scores, on val molecules with a match and ensemble probability at
# least 0.5. Null: atom scores permuted within each molecule (1000 permutations).

# %%
mols = [heavy_atom_mol(g.smiles) for g in val_graphs]
assert all(m.GetNumAtoms() == n for m, n in zip(mols, n_atoms)), "atom order must match the graph"
matches = [pattern_atoms(m, config.AHR_PATTERNS, config.FUSED_AROMATIC_NAME, config.FUSED_AROMATIC_MIN_RINGS) for m in mols]
NAMES = list(config.AHR_PATTERNS) + [config.FUSED_AROMATIC_NAME]
matches = [{**m, "any pattern": set().union(*m.values())} for m in matches]
NAMES.append("any pattern")


def null_enrichment(scores, matched, n):
    """Enrichment of n random permutations of the scores of one molecule."""
    positive = np.clip(scores, 0, None)
    permuted = rng.permuted(np.tile(positive, (n, 1)), axis=1)
    return permuted[:, list(matched)].sum(axis=1) / positive.sum() / (len(matched) / len(scores))


def chemistry_row(name):
    has = np.array([len(m[name]) > 0 for m in matches])
    qualifying = np.where(has & (p_ens >= 0.5))[0]
    observed = np.array([enrichment(ensemble_scores[i], matches[i][name]) for i in qualifying])
    valid = np.isfinite(observed)
    row = {"pattern": name, "molecules with match": int(has.sum()),
           "positive rate, matches": f"{y[has].mean():.3f} ({int(y[has].sum())}/{has.sum()})" if has.any() else "-",
           "positive rate, others": f"{y[~has].mean():.3f} ({int(y[~has].sum())}/{(~has).sum()})",
           "mean p, matches": f"{p_ens[has].mean():.3f}" if has.any() else "-", "mean p, others": f"{p_ens[~has].mean():.3f}",
           "qualifying (p>=0.5)": int(valid.sum())}
    if valid.sum() == 0:
        return row, None
    nulls = np.array([null_enrichment(ensemble_scores[i], matches[i][name], config.ENRICHMENT_PERMUTATIONS) for i in qualifying[valid]])
    null_means = nulls.mean(axis=0)
    low, high = bootstrap_interval(np.mean, N, SEED, observed[valid])
    row.update({"enrichment": f"{observed[valid].mean():.2f} ({low:.2f} to {high:.2f})",
                "null": f"{null_means.mean():.2f} ({np.percentile(null_means, 2.5):.2f} to {np.percentile(null_means, 97.5):.2f})"})
    return row, (valid.sum(), low, high, np.percentile(null_means, 2.5), np.percentile(null_means, 97.5))


results = {name: chemistry_row(name) for name in NAMES}
table = pd.DataFrame([r for r, _ in results.values()])
print(table.iloc[:, :7].to_string(index=False))
print()
print(table[["pattern", "qualifying (p>=0.5)", "enrichment", "null"]].to_string(index=False))

# %%
for name, (row, stats) in results.items():
    if stats is None or stats[0] < config.MIN_QUALIFYING:
        print(f"{name}: too few molecules ({row['qualifying (p>=0.5)']} with a match and p >= 0.5); no claim.")
        continue
    n, low, high, null_low, null_high = stats
    verdict = ("positive attribution is enriched on matched atoms (interval above the null range)" if low > null_high else
               "positive attribution is depleted on matched atoms (interval below the null range)" if high < null_low else
               "no clear difference from chance")
    print(f"{name} ({n} molecules): enrichment {row['enrichment']} vs null {row['null']} -> {verdict}.")

# %% [markdown]
# ## 6. Randomisation extra (seed-0 model)
# Spearman of the atom scores of the trained seed-0 model with those of a re-initialised model, signed and absolute (same seeds as 8A).
# If the head-only result of 8A (-0.57) was a sign flip, the absolute scores should correlate positively.

# %%
trained = by_seed[0]


def per_molecule(other, transform):
    return np.array([spearmanr(transform(a), transform(b)).correlation if len(a) > 2 else np.nan for a, b in zip(trained, other)], dtype=float)


rows = {}
for name, head_only in [("(i) head re-initialised", True), ("(ii) all layers re-initialised", False)]:
    other = attribute_graphs(reinitialised(models[0], head_only, SEED), val_graphs, config.IG_STEPS)[0]
    rows[name] = {kind: f"median {np.nanmedian(c):+.2f} ({np.nanpercentile(c, 10):+.2f} to {np.nanpercentile(c, 90):+.2f})"
                  for kind, c in [("signed scores", per_molecule(other, lambda v: v)), ("absolute scores", per_molecule(other, np.abs))]}
    rows[name]["_abs_median"] = np.nanmedian(per_molecule(other, np.abs))
    rows[name]["_signed_median"] = np.nanmedian(per_molecule(other, lambda v: v))
print(pd.DataFrame(rows).T[["signed scores", "absolute scores"]].to_string())
head = rows["(i) head re-initialised"]
print("\nWas the head-only result a sign flip?",
      "Consistent with a sign flip: the absolute scores correlate positively, so the same atoms matter and only the direction changed."
      if head["_abs_median"] > 0.5 and head["_signed_median"] < 0 else
      "Not explained by a sign flip: the absolute scores do not correlate strongly either.")

# %% [markdown]
# ## 7. Figure: the 8A examples with ensemble-mean scores and stability

# %%
p0 = P[0]
EXAMPLE_IDS_8A = ["TOX29116", "TOX704", "TOX25848", "TOX2020", "TOX28165", "TOX26388", "TOX4104", "TOX24446"]


def pick_examples():
    """Same rule as 8A: most confident cases (seed-0 probability) with at least 6 heavy atoms."""
    large = n_atoms >= config.DELETION_MIN_ATOMS

    def top(mask, n, reverse):
        idx = np.where(mask & large)[0]
        return list(idx[np.argsort(p0[idx])[::-1 if reverse else 1][:n]])
    return ([(i, "true positive") for i in top((y == 1) & (p0 >= 0.5), 3, True)] + [(i, "false negative") for i in top((y == 1) & (p0 < 0.5), 2, False)]
            + [(i, "false positive") for i in top((y == 0) & (p0 >= 0.5), 2, True)] + [(i, "true negative") for i in top((y == 0) & (p0 < 0.5), 1, False)])


examples = pick_examples()
assert [val_ids[i] for i, _ in examples] == EXAMPLE_IDS_8A, "must be the same molecules as in 8A"
fig, axes = plt.subplots(2, 4, figsize=(16, 9))
for ax, (i, kind) in zip(axes.ravel(), examples):
    ax.imshow(draw_attribution(mols[i], ensemble_scores[i]))
    ax.set_title(f"{val_ids[i]}: {kind}\nlabel {y[i]}, ensemble probability {p_ens[i]:.2f}", fontsize=10)
    ax.axis("off")
    bar = ax.inset_axes([0.15, -0.09, 0.7, 0.06])
    bar.barh([0], [spearman_stab[i]], color="#4C78A8")
    bar.set(xlim=(-1, 1), yticks=[], xticks=[-1, 0, 1])
    bar.set_xlabel(f"stability (mean pairwise Spearman) {spearman_stab[i]:.2f}", fontsize=8)
    bar.tick_params(labelsize=7)
fig.suptitle("Ensemble-mean integrated gradients, 5 hybrid seeds (red = towards positive, blue = towards negative)")
fig.tight_layout()
fig.savefig(config.FIGURES / "08b_ensemble_attribution.png", dpi=130)
plt.show()
print(pd.DataFrame([{"mol_id": val_ids[i], "kind": k, "stability Spearman": round(spearman_stab[i], 2),
                     "top-3 Jaccard": round(jaccard_stab[i], 2)} for i, k in examples]).to_string(index=False))

# %% [markdown]
# ## Findings
# - **Completeness** passes for all 5 seeds (median relative error 0.16% to 0.29%).
# - **Stability across seeds is moderate.** Over 593 molecules with at least 6 heavy atoms, the median mean-pairwise Spearman is 0.456
#   (10th to 90th percentile 0.159 to 0.668) and the median top-3 Jaccard is 0.270 (0.110 to 0.600), against 0.108 (0.058 to 0.251)
#   for random scores. Seeds highlight the same atoms more than chance, but far from identically: typically about one of three top-3
#   atoms is shared. Single-seed atom maps should not be over-read; the ensemble mean is the more reliable view.
# - **Stability does not track confidence.** Spearman of stability with epistemic +0.01 (-0.08 to +0.08) and with 0.5 - |p - 0.5|
#   +0.03 (-0.05 to +0.11); median stability 0.400 (most confident third), 0.463 and 0.462 (least confident third).
# - **Exploratory: instability does not detect wrong predictions.** ROC-AUC 0.518 (0.443 to 0.588), against 0.877 (0.840 to 0.911)
#   for the plain probability uncertainty; difference -0.359 (-0.438 to -0.282). Not useful as an error signal.
# - **Chemistry check (pre-registered list, ensemble-mean scores, molecules with a match and probability at least 0.5).** Only two rows
#   have at least 10 qualifying molecules. Benzimidazole (10 molecules): enrichment 1.33 (1.20 to 1.47) against a permutation null of
#   1.00 (0.91 to 1.09): positive attribution sits more on the matched atoms than chance within the molecule. Any pattern (22 molecules):
#   1.38 (1.25 to 1.52) against 1.00 (0.93 to 1.07), same conclusion. Naphthalene (7), indole (3), fused aromatic (6), quinoline (1)
#   have too few molecules, and benzothiazole, azo and flavone have none with p >= 0.5, so no claim is made for them (point values
#   1.44, 1.74, 1.11 are not reported as results). Descriptively, molecules with a match are far more often positive (any pattern 23 of
#   51 = 45%, against 54 of 567 = 10% for the others), except quinoline (1 of 11). Reading: the model puts extra positive attribution on
#   fused heteroaromatic cores in predicted actives. This supports that the model reacts to these structures, not that they cause the
#   activity.
# - **Caveats for the chemistry check.** The null tests atoms against other atoms of the same molecule; it does not test whether
#   any aromatic atom would be enriched equally. Two of the nine rows qualify, "any pattern" contains the benzimidazole molecules (not
#   independent), and nothing is corrected for multiple tests. The pattern list is from general knowledge and is to be checked against
#   an AhR review before the README.
# - **Head-only check from 8A.** The sign-flip explanation is **not supported**: absolute scores of the head-only model correlate
#   +0.32 (-0.31 to +0.68) with the trained ones, not strongly. The all-layers model gives about the same absolute correlation (+0.33,
#   -0.11 to +0.68), so a modest part of the absolute attribution comes from the input itself (atoms with large feature values get large
#   scores whatever the weights are). The signed head-only value -0.57 (all layers -0.14) remains unexplained.
# - **Figure** (`reports/figures/08b_ensemble_attribution.png`): same 8 molecules as in 8A with ensemble-mean scores. Fused ring cores
#   are red in the confident true positives and also in the false positives (stability 0.12 to 0.50). The stability bar is the only
#   cue about reliability of the map; the lowest here is 0.12 (TOX704).
# - **Limits.** 77 validation positives (23 positives among pattern matches); one model family; attributions describe the model, not
#   toxicity; zero baseline; the SMARTS list is checked against a review before the README.

# %% [markdown]
# ## 8. Post hoc, not pre-registered: is the enrichment more than an aromatic-atom effect?
# Added after the results above; it does not change them. Same molecules as the "any pattern" row (a match and ensemble
# probability at least 0.5), same enrichment formula and ensemble-mean scores. Control (i): all aromatic atoms. Control (ii):
# aromatic atoms that are not in any matched pattern (molecules without such atoms are dropped). Paired bootstrap over molecules
# of the difference (pattern enrichment minus control enrichment), 1000 resamples.

# %%
qualifying = [i for i in range(len(mols)) if matches[i]["any pattern"] and p_ens[i] >= 0.5]
aromatic = {i: {a.GetIdx() for a in mols[i].GetAtoms() if a.GetIsAromatic()} for i in qualifying}
pattern_e = np.array([enrichment(ensemble_scores[i], matches[i]["any pattern"]) for i in qualifying])
controls = {"(i) all aromatic atoms": [aromatic[i] for i in qualifying],
            "(ii) aromatic atoms outside the patterns": [aromatic[i] - matches[i]["any pattern"] for i in qualifying]}
verdicts = {}
for name, atom_sets in controls.items():
    control_e = np.array([enrichment(ensemble_scores[i], s) for i, s in zip(qualifying, atom_sets)])
    keep = np.isfinite(pattern_e) & np.isfinite(control_e)
    diff = pattern_e[keep] - control_e[keep]
    low, high = bootstrap_interval(np.mean, N, SEED, diff)
    verdicts[name] = (low, high)
    print(f"{name}: {keep.sum()} molecules, pattern enrichment {pattern_e[keep].mean():.2f}, control {control_e[keep].mean():.2f}, "
          f"difference {diff.mean():+.2f} (95% interval {low:+.2f} to {high:+.2f})")
low_i, high_i = verdicts["(i) all aromatic atoms"]
low_ii, high_ii = verdicts["(ii) aromatic atoms outside the patterns"]
print("\nPlain sentence:", "the enrichment is more than an aromatic-atom effect (pattern atoms beat both controls)."
      if low_i > 0 and low_ii > 0 else
      "the enrichment is not clearly more than an aromatic-atom effect (at least one control interval includes 0 or is above 0)."
      if min(high_i, high_ii) >= 0 or min(low_i, low_ii) <= 0 else "the pattern atoms are enriched less than the aromatic controls.")

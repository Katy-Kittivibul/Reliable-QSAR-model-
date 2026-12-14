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
# # Stage 9: Lab decision simulation (budget k)
# If a lab can test only k = 10 or 20 compounds out of a library of 200, which strategy finds the most true positives (NR-AhR active)?
# Strategies, settings and the skip rules were fixed in PLAN.md before any result. **This is a rehearsal on validation** (`SPLIT = "val"`).
# The real numbers come from one run with `SPLIT = "test"` at the end, with these exact settings. Nothing is tuned here.

# %%
SPLIT = "val"  # "val" for the rehearsal; "test" once, at the very end, with nothing changed

# %%
import json
import sys
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.decision import hits, interval, make_libraries, pick_topk, scaffold_groups, summarise
from src.models import Hybrid
from src.uq import nearest_train_similarity, predict_members, predict_sets

assert SPLIT in ("val", "test")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K_LIST, N = config.BUDGETS, config.N_BOOTSTRAP

# %% [markdown]
# ## 1. Data for the chosen split
# Labels, hybrid ensemble probabilities (mean and standard deviation over the 5 members), unweighted logistic regression,
# nearest-train Tanimoto similarity (training molecules only), conformal sets from the saved thresholds, scaffold groups.
# Saved prediction files are used when they exist (validation); otherwise the saved models predict (test).

# %%
split_df = pd.read_csv(config.SPLIT_CSV)
target = pd.read_csv(config.TARGET_CSV).set_index("mol_id")
ids = split_df.loc[split_df["split"] == SPLIT, "mol_id"].tolist()
train_ids = split_df.loc[split_df["split"] == "train", "mol_id"].tolist()
y = target.loc[ids, "label"].to_numpy().astype(int)
groups = scaffold_groups(target.loc[ids, "smiles"], ids)


def saved_probs(path):
    """Probabilities from a saved prediction file, in the order of ids; None if there is no such file."""
    path = Path(str(path).replace("val_pred", f"{SPLIT}_pred"))
    if not path.exists():
        return None
    pred = pd.read_csv(path).set_index("mol_id").loc[ids]
    assert (pred["y_true"].to_numpy() == y).all(), "labels must match"
    return pred["y_prob"].to_numpy()


def hybrid_member_probs():
    """Array [5, n]: each hybrid member's probability."""
    saved = [saved_probs(str(config.HYBRID_PRED).format(seed=s)) for s in config.FINAL_SEEDS]
    if all(s is not None for s in saved):
        return np.array(saved)
    graphs = {g.mol_id: g for g in torch.load(config.graphs_path(SPLIT), weights_only=False)}
    graphs = [graphs[m] for m in ids]
    s = config.GNN_CHOSEN
    models = []
    for seed in config.FINAL_SEEDS:
        model = Hybrid(graphs[0].x.shape[1], graphs[0].edge_attr.shape[1], graphs[0].desc.shape[1], hidden=s["hidden"],
                       depth=s["depth"], dropout=s["dropout"], desc_hidden=config.HYBRID_DESC_HIDDEN, **config.HYBRID_CHOSEN).to(device)
        model.load_state_dict(torch.load(str(config.HYBRID_WEIGHTS).format(seed=seed), map_location=device))
        models.append(model.eval())
    return predict_members(models, graphs)


def logistic_probs():
    """Unweighted logistic regression (same settings as 6D, fitted on train only)."""
    saved = saved_probs(config.VAL_PRED_BASELINE_UNWEIGHTED)
    if saved is not None:
        return saved
    desc = pd.read_csv(config.DESCRIPTORS_SCALED_CSV).set_index("mol_id").drop(columns="split")
    model = LogisticRegression(C=config.UNWEIGHTED_LR_C, max_iter=2000, random_state=config.SEED)
    model.fit(desc.loc[train_ids], target.loc[train_ids, "label"])
    return model.predict_proba(desc.loc[ids])[:, 1]


def similarity_to_train():
    morgan = np.load(config.MORGAN_NPZ, allow_pickle=True)
    row_of = {m: i for i, m in enumerate(morgan["mol_id"])}
    return nearest_train_similarity(morgan["fp"][[row_of[m] for m in ids]], morgan["fp"][[row_of[m] for m in train_ids]])


P = hybrid_member_probs()
p_mean, p_std = P.mean(axis=0), P.std(axis=0)  # population standard deviation over the 5 members
p_lr = logistic_probs()
similarity = similarity_to_train()
with open(config.CONFORMAL_THRESHOLDS) as f:
    t = json.load(f)["thresholds"][f"class-conditional_alpha{config.CONFORMAL_ALPHA_DECISION}"]
sets = predict_sets(p_mean, np.array([t["negative"], t["positive"]]))
only_positive, only_negative = sets[:, 1] & ~sets[:, 0], sets[:, 0] & ~sets[:, 1]
print(f"Split: {SPLIT}. {len(y)} molecules, {y.sum()} positives ({y.mean():.3f}), {len(set(groups))} scaffold groups.")
print(f"Similarity to train: median {np.median(similarity):.2f}; at least {config.SIMILARITY_MIN}: {(similarity >= config.SIMILARITY_MIN).mean():.1%}.")
print(f"Conformal sets (alpha {config.CONFORMAL_ALPHA_DECISION}): only positive {only_positive.sum()}, only negative {only_negative.sum()}, "
      f"both {(sets.all(axis=1)).sum()}, empty {(~sets.any(axis=1)).sum()}.")

# %% [markdown]
# ## 2. Simulation
# 200 bootstrap resamples of the molecules (the unique molecules of each resample, about 63%). From each pool, 50 libraries of
# 200 molecules drawn without replacement. Every strategy sees the same libraries (paired). Strategies 1 to 6 are pre-registered;
# the logistic regression and the oracle (positives first) are reference rows. Fill rule for strategies 3 and 5: if fewer than k
# candidates, add the highest remaining probabilities.

# %%
p_lcb = p_mean - p_std
STRATEGIES = {  # name -> (scores, mask, max per scaffold, pre-registered)
    "1 random": (None, None, None, True),
    "2 top probability": (p_mean, None, None, True),
    "3 probability, in domain (sim >= 0.40)": (p_mean, similarity >= config.SIMILARITY_MIN, None, True),
    "4 cautious (mean - 1 std)": (p_lcb, None, None, True),
    "5 probability, conformal {positive}": (p_mean, only_positive, None, True),
    "6 cautious, max 2 per scaffold": (p_lcb, None, config.MAX_PER_SCAFFOLD, True),
    "ref: logistic regression": (p_lr, None, None, False),
    "ref: oracle": (y.astype(float), None, None, False),
}


def run_strategy(name, library, rng, k):
    """Picked indices (into the whole split) and fill flag for one library."""
    scores, mask, cap, _ = STRATEGIES[name]
    scores = rng.random(len(library)) if scores is None else scores[library]
    mask = None if mask is None else mask[library]
    picked, filled = pick_topk(scores, k, mask, True, cap, None if cap is None else groups[library])
    return library[picked], filled


draws = make_libraries(len(y), config.LIBRARY_SIZE, config.DECISION_BOOTSTRAPS, config.LIBRARIES_PER_BOOTSTRAP, config.SEED)
pools = [pool for pool, _ in draws]
shape = (len(draws), config.LIBRARIES_PER_BOOTSTRAP)
library_rate = np.array([[y[lib].mean() for lib in libs] for _, libs in draws])
rng = np.random.default_rng(config.SEED + 1)
raw = {}  # (strategy, k) -> dict of arrays [n_boot, n_lib]
for name in STRATEGIES:
    for k in K_LIST:
        cell = {key: np.zeros(shape) for key in ("hits", "scaffolds", "similarity", "filled")}
        for b, (_, libs) in enumerate(draws):
            for j, library in enumerate(libs):
                picked, filled = run_strategy(name, library, rng, k)
                cell["hits"][b, j], cell["filled"][b, j] = hits(y, picked), filled
                cell["scaffolds"][b, j], cell["similarity"][b, j] = len(set(groups[picked])), similarity[picked].mean()
        raw[(name, k)] = cell
print(f"{len(draws)} resamples x {config.LIBRARIES_PER_BOOTSTRAP} libraries = {shape[0] * shape[1]} libraries per strategy and k.")
print(f"Mean pool size {np.mean([len(p) for p in pools]):.0f} molecules; mean library positive rate {library_rate.mean():.4f}.")

# %% [markdown]
# ## 3. Hits table
# Mean hits with the 2.5 to 97.5 percentile range over all libraries. Enrichment = mean hits / (k x mean library positive rate).
# Scaffolds = mean distinct scaffold groups among the picks. Similarity = mean nearest-train Tanimoto of the picks.
# Fill = share of libraries where strategy needed a fill.

# %%
rows = []
for name in STRATEGIES:
    for k in K_LIST:
        c = raw[(name, k)]
        s = summarise(c["hits"].ravel(), k, library_rate.ravel(), c["scaffolds"].ravel(), c["similarity"].ravel(), c["filled"].ravel())
        rows.append({"strategy": name, "k": k, "mean hits": f"{s['mean hits']:.2f} ({s['low']:.0f} to {s['high']:.0f})",
                     "enrichment": f"{s['enrichment']:.2f}", "scaffolds": f"{s['distinct scaffolds']:.1f}",
                     "similarity": f"{s['mean similarity']:.2f}", "fill share": f"{s['fill share']:.1%}"})
hits_table = pd.DataFrame(rows)
for k in K_LIST:
    print(f"\nk = {k}")
    print(hits_table[hits_table["k"] == k].drop(columns="k").to_string(index=False))

# %% [markdown]
# ## 4. Sanity check: the random strategy
# Mean hits of random picks must be close to k times the positive rate of the libraries.

# %%
for k in K_LIST:
    got, expected = raw[("1 random", k)]["hits"].mean(), k * library_rate.mean()
    print(f"k = {k}: random mean hits {got:.3f}, k x positive rate {expected:.3f}, "
          f"{'OK' if abs(got - expected) < 0.1 * max(expected, 1) else 'CHECK'}")

# %% [markdown]
# ## 5. Paired differences against strategy 2 (top probability)
# Difference in hits (strategy minus strategy 2) on the same libraries. The interval is over the 200 pool resamples (each point is
# the mean difference over its 50 libraries), so it reflects pool and library variation. **It describes this validation set, not
# uncertainty about new data.** Verdict: better or worse only if the 95% interval excludes 0.

# %%
BASE = "2 top probability"
diff_rows = []
for k in K_LIST:
    for name in STRATEGIES:
        if name == BASE:
            continue
        d = raw[(name, k)]["hits"] - raw[(BASE, k)]["hits"]
        low, high = interval(d.mean(axis=1))
        verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
        diff_rows.append({"k": k, "strategy": name, "mean difference": f"{d.mean():+.3f}", "95% interval": f"{low:+.3f} to {high:+.3f}",
                          "verdict": verdict})
diff_table = pd.DataFrame(diff_rows)
print(diff_table.to_string(index=False))
print()
for r in diff_rows:
    print(f"k = {r['k']}, {r['strategy']}: {r['verdict']} than top probability "
          f"(difference {r['mean difference']}, interval {r['95% interval']})." if r["verdict"] != "no clear difference" else
          f"k = {r['k']}, {r['strategy']}: no clear difference from top probability (difference {r['mean difference']}, interval {r['95% interval']}).")
for k in K_LIST:
    same = [r["strategy"] for r in diff_rows if r["k"] == k and r["verdict"] == "no clear difference" and r["strategy"][0] in "3456"]
    print(f"\nk = {k}: strategies 3 to 6 with no clear difference from the plain ranking: {len(same)} of 4.")

# %% [markdown]
# ## 6. Figure: mean hits per strategy

# %%
COLOURS = {True: "#4C78A8", False: "#BBBBBB"}
fig, axes = plt.subplots(1, len(K_LIST), figsize=(12, 4.8), sharey=True)
names = list(STRATEGIES)
for ax, k in zip(axes, K_LIST):
    means = [raw[(n, k)]["hits"].mean() for n in names]
    ranges = np.array([interval(raw[(n, k)]["hits"].ravel()) for n in names])
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, means, xerr=[np.array(means) - ranges[:, 0], ranges[:, 1] - np.array(means)], color=[COLOURS[STRATEGIES[n][3]] for n in names],
            error_kw={"ecolor": "#333333", "capsize": 3, "lw": 1})
    for yy, m in zip(ypos, means):
        ax.text(m + 0.15, yy + 0.32, f"{m:.2f}", fontsize=8, va="center")
    ax.set_yticks(ypos, names)
    ax.set(xlabel="true positives found (mean; bar 2.5 to 97.5 pct)", title=f"k = {k} of {config.LIBRARY_SIZE}")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Hits per strategy, {SPLIT} rehearsal (grey = reference rows)")
fig.tight_layout()
fig.savefig(config.FIGURES / "09_budget_hits.png", dpi=130)
plt.show()

# %% [markdown]
# ## 7. Second decision: which molecules can be skipped?
# Rule A: skip molecules whose conformal set is {negative}. Rule B: skip the same number of molecules with the lowest ensemble
# probability. Report the skipped share and the share of all true positives hidden among the skipped. Interval: the 200 pools.

# %%
def skip_stats(pool):
    n_skip = int(only_negative[pool].sum())
    lowest = pool[np.argsort(p_mean[pool], kind="stable")[:n_skip]]
    skipped_a = pool[only_negative[pool]]
    return {"A share": n_skip / len(pool), "A hidden": y[skipped_a].sum() / y[pool].sum(),
            "B share": n_skip / len(pool), "B hidden": y[lowest].sum() / y[pool].sum()}


stats = pd.DataFrame([skip_stats(pool) for pool in pools])
everything = skip_stats(np.arange(len(y)))
skip_table = pd.DataFrame([
    {"rule": name, "skipped share": f"{everything[f'{r} share']:.1%} ({stats[f'{r} share'].quantile(.025):.1%} to {stats[f'{r} share'].quantile(.975):.1%})",
     "true positives hidden": f"{everything[f'{r} hidden']:.1%} ({stats[f'{r} hidden'].quantile(.025):.1%} to {stats[f'{r} hidden'].quantile(.975):.1%})"}
    for r, name in [("A", "A: conformal set {negative}"), ("B", "B: lowest probability, same share")]])
print(skip_table.to_string(index=False))
print(f"\nPlain sentence: skipping the {everything['A share']:.0%} of molecules with a confident-negative conformal set hides "
      f"{everything['A hidden']:.1%} of the true positives ({stats['A hidden'].quantile(.025):.1%} to {stats['A hidden'].quantile(.975):.1%} over pool resamples); "
      f"skipping the same number by lowest probability hides {everything['B hidden']:.1%}.")

# %% [markdown]
# ## Findings (validation rehearsal, 618 molecules, 77 positives; test not used)
# - **Any model ranking beats random by a wide margin.** At k = 10 the plain probability ranking finds 7.19 positives per library
#   against 1.27 for random (enrichment 5.8 against 1.0); at k = 20, 11.73 against 2.51 (4.7 against 1.0). The random row matches
#   k x positive rate (1.27 vs 1.25 and 2.51 vs 2.50), so the simulation is sound. The oracle finds 10.0 and 19.8.
# - **Most strategies equal the plain ranking.** Strategies 3 to 6 are not clearly different from strategy 2 at either k (all paired
#   intervals include 0). Strategy 4 (mean minus 1 std) is +0.07 and +0.08 hits, with intervals of about +-0.3: the seed spread adds
#   nothing, in line with 7A (members agree closely). Strategy 5 is identical to strategy 2 (difference exactly 0): the class-conditional
#   {positive} set is every molecule with p above 0.248, so the top k is always inside it and the filter never bites; the fill was never needed
#   (0% for all strategies). Strategy 6 (scaffold cap) costs -0.08 and -0.25 hits (not clear) and gains about 0.6 to 0.9 distinct scaffolds.
# - **In-domain filtering (strategy 3) points to fewer hits** (-0.77 at k = 10, -1.19 at k = 20) but the intervals include 0, so no
#   claim. It does raise the mean similarity of the picks (0.52 vs 0.46 and 0.51 vs 0.44). Many actives sit at low similarity, so the
#   filter may hide some.
# - **The logistic regression reference is not clearly different from the hybrid** (-0.21 and +0.13 hits), as in 6D.
# - **Skip decision.** Skipping molecules with a confident-negative conformal set removes 65.9% of the library and hides 7.8% of
#   the true positives (6 of 77; 2.4% to 11.6% over pool resamples). Rule B (lowest probability, same share) is identical: the {negative}
#   set is exactly the molecules with p below 0.071, so conformal gives the same ranking cut, plus the coverage statement from 7B.
# - **Limits.** 77 validation positives. The thresholds, similarity cut and models were chosen on this validation set (the conformal
#   thresholds are fitted on all of it, so the conformal rows are optimistic here). The strategies and settings were fixed before the
#   results and are unchanged. Intervals describe pool and library variation in this validation set, not uncertainty about new data;
#   the 200 libraries share molecules, so they are not independent. Differences smaller than the intervals are not claimed. The real
#   numbers come from one run with `SPLIT = "test"` at the end.

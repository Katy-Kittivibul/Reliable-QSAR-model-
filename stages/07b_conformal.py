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
# # Stage 7B: Conformal prediction
# Split conformal prediction on the hybrid ensemble probability. Nonconformity score = 1 - probability of the true class.
# Two methods: marginal (one threshold) and class-conditional (one threshold per true class). Developed with 200 repeated
# stratified half-splits of the validation set (calibrate on one half, evaluate on the other). Validation only, no test set.

# %%
import json
import sys
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.uq import (fit_conformal, nearest_train_similarity, predict_sets, set_summary, tercile_bins, wrong_prediction)

SEED = config.SEED
METHODS = {"marginal": False, "class-conditional": True}

# %% [markdown]
# ## 1. Data: hybrid ensemble probabilities, labels, similarity bins

# %%
train_graphs = torch.load(config.graphs_path("train"), weights_only=False)
val_graphs = torch.load(config.graphs_path("val"), weights_only=False)
val_ids = [g.mol_id for g in val_graphs]
y = np.array([int(g.y) for g in val_graphs])


def saved_probs(path):
    pred = pd.read_csv(path).set_index("mol_id").loc[val_ids]
    assert (pred["y_true"].to_numpy() == y).all(), "labels must match"
    return pred["y_prob"].to_numpy()


p = np.mean([saved_probs(str(config.HYBRID_PRED).format(seed=s)) for s in config.FINAL_SEEDS], axis=0)

# Same similarity and terciles as 7A (recomputed, not saved there)
morgan = np.load(config.MORGAN_NPZ, allow_pickle=True)
row_of = {m: i for i, m in enumerate(morgan["mol_id"])}
similarity = nearest_train_similarity(morgan["fp"][[row_of[m] for m in val_ids]],
                                      morgan["fp"][[row_of[g.mol_id] for g in train_graphs]])
bins = tercile_bins(similarity, config.SIMILARITY_BINS)
assert (bins == pd.qcut(pd.Series(similarity).rank(method="first"), config.SIMILARITY_BINS, labels=False).to_numpy()).all()
print(f"{len(y)} validation molecules, {y.sum()} positives. Similarity bins (low, middle, high): {np.bincount(bins)}")

# %% [markdown]
# ## 2. Repeated half-splits: coverage and set sizes
# 200 stratified half-splits (fixed seed). In each: calibrate on one half, evaluate on the other half.
# For each alpha (target coverage 1 - alpha) and each method.

# %%
splits = list(StratifiedShuffleSplit(config.CONFORMAL_REPEATS, test_size=0.5, random_state=SEED).split(p, y))


def run_repeats(alpha, class_conditional):
    """One set_summary per repeat, evaluated on the half not used for calibration."""
    rows = []
    for cal, test in splits:
        thresholds = fit_conformal(p[cal], y[cal], alpha, class_conditional)
        rows.append(set_summary(predict_sets(p[test], thresholds), y[test]))
    return pd.DataFrame(rows)


results = {(m, a): run_repeats(a, cc) for m, cc in METHODS.items() for a in config.CONFORMAL_ALPHAS}


def mean_range(values, digits=3):
    low, high = np.percentile(values, [2.5, 97.5])
    return f"{values.mean():.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"


COLUMNS = {"coverage": "coverage", "coverage_positive": "cov. positives", "coverage_negative": "cov. negatives", "mean_size": "mean size"}
SHARES = {"singleton_negative": "{neg}", "singleton_positive": "{pos}", "both": "both", "empty": "empty"}
index = pd.MultiIndex.from_tuples([(m, f"{1 - a:.2f}") for m, a in results], names=["method", "target"])
print("Mean (2.5 to 97.5 percentile over 200 repeats)\n")
print(pd.DataFrame([{n: mean_range(r[c]) for c, n in COLUMNS.items()} for r in results.values()], index=index).to_string())
print()
print(pd.DataFrame([{n: mean_range(r[c]) for c, n in SHARES.items()} for r in results.values()], index=index).to_string())

# %%
fig, ax = plt.subplots(figsize=(6, 5))
targets = [1 - a for a in config.CONFORMAL_ALPHAS]
ax.plot([0.75, 1], [0.75, 1], color="grey", linestyle="--", label="target")
for (method, color, shift) in [("marginal", "#4C78A8", -0.004), ("class-conditional", "#F58518", 0.004)]:
    column = [results[(method, a)]["coverage_positive"] for a in config.CONFORMAL_ALPHAS]
    mean = np.array([c.mean() for c in column])
    low = mean - np.array([np.percentile(c, 2.5) for c in column])
    high = np.array([np.percentile(c, 97.5) for c in column]) - mean
    ax.errorbar(np.array(targets) + shift, mean, yerr=[low, high], fmt="o", color=color, capsize=3, label=method)
ax.set(xlabel="Target coverage (1 - alpha)", ylabel="Coverage of positives (mean, 2.5 to 97.5 range)",
       title="Coverage of positives over 200 half-splits")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
config.FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(config.FIGURES / "07b_coverage.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. Plain sentences
# A gap of more than 0.01 below the target counts as under-coverage.

# %%
TOL = 0.01
for m in METHODS:
    for a in config.CONFORMAL_ALPHAS:
        r = results[(m, a)]
        pos, overall = r["coverage_positive"], r["coverage"]
        low_o, high_o = np.percentile(overall, [2.5, 97.5])
        print(f"{m}, target {1 - a:.2f}: overall {overall.mean():.3f} (range {low_o:.3f} to {high_o:.3f}); "
              f"positives {pos.mean():.3f} (range {np.percentile(pos, 2.5):.3f} to {np.percentile(pos, 97.5):.3f}); "
              f"a single split misses the target in {(overall < 1 - a - TOL).mean():.0%} of repeats (overall) "
              f"and {(pos < 1 - a - TOL).mean():.0%} (positives)")
under = [results[("marginal", a)]["coverage_positive"].mean() < 1 - a - TOL for a in config.CONFORMAL_ALPHAS]
held = [results[("class-conditional", a)]["coverage_positive"].mean() >= 1 - a - TOL for a in config.CONFORMAL_ALPHAS]
print(f"\nMarginal conformal under-covers positives at {sum(under)} of 3 alpha levels. "
      f"Class-conditional holds the positive target on average at {sum(held)} of 3 levels.")

# %% [markdown]
# ## 4. Decision value (alpha = 0.1, class-conditional)
# Molecules with a one-class set are "decided". Compare with keeping the same share of molecules by the plain probability
# confidence 0.5 - |p - 0.5|. Errors for a conformal singleton are the set label differing from the truth; the error at
# threshold 0.5 is also shown, so the two subsets can be compared on the same footing. Averages over the 200 evaluation halves.

# %%
def decision_value(cal, test, alpha=0.1, class_conditional=True):
    thresholds = fit_conformal(p[cal], y[cal], alpha, class_conditional)
    sets, p_t, y_t = predict_sets(p[test], thresholds), p[test], y[test]
    single = sets.sum(axis=1) == 1
    wrong = wrong_prediction(y_t, p_t)
    set_label = sets[:, 1].astype(int)  # for singletons: 1 if the set is {positive}
    k = int(single.sum())
    plain_keep = np.zeros(len(y_t), bool)
    plain_keep[np.argsort(0.5 - np.abs(p_t - 0.5), kind="stable")[:k]] = True
    other = ~single
    return {"share singleton": single.mean(), "singleton: set-label error": (set_label[single] != y_t[single]).mean(),
            "singleton: error at 0.5": wrong[single].mean(), "plain top-share: error at 0.5": wrong[plain_keep].mean(),
            "overlap with plain subset": (single & plain_keep).sum() / k,
            "both/empty: error at 0.5": wrong[other].mean(), "both/empty: share of positives": y_t[other].mean(),
            "singleton: share of positives": y_t[single].mean()}


decisions = pd.DataFrame([decision_value(cal, test) for cal, test in splits])
print(pd.Series({c: mean_range(decisions[c]) for c in decisions}).to_string())
diff = decisions["singleton: error at 0.5"] - decisions["plain top-share: error at 0.5"]
print(f"\nError at 0.5, conformal singletons minus plain top-share subset: mean {diff.mean():+.4f} "
      f"(2.5 to 97.5 range {np.percentile(diff, 2.5):+.4f} to {np.percentile(diff, 97.5):+.4f})")
print("Does conformal pick a better subset than the plain probability?",
      "No: it is nearly the same subset." if decisions["overlap with plain subset"].mean() > 0.9 else
      "No. It picks a different subset, and its error rate at 0.5 is higher than the plain subset of the same size.")
marginal = pd.DataFrame([decision_value(cal, test, class_conditional=False) for cal, test in splits])
print(f"Check with the marginal method (one threshold, symmetric around 0.5): overlap with the plain subset "
      f"{marginal['overlap with plain subset'].mean():.3f}, so it is the plain ranking. The class-conditional sets use two "
      "different cut-offs on p, so they are not symmetric around 0.5.")

# %% [markdown]
# ## 5. Coverage by similarity bin (alpha = 0.1, class-conditional)
# Coverage on the evaluation half, per similarity bin and per class, over the 200 repeats.
# Bins with no molecule of a class in a half are skipped for that repeat.

# %%
def bin_coverage(cal, test, alpha=0.1):
    thresholds = fit_conformal(p[cal], y[cal], alpha, class_conditional=True)
    sets, y_t, b_t = predict_sets(p[test], thresholds), y[test], bins[test]
    covered = sets[np.arange(len(y_t)), y_t]
    out = {}
    for b, name in enumerate(["low", "middle", "high"]):
        for label, mask in [("all", b_t == b), ("positives", (b_t == b) & (y_t == 1)), ("negatives", (b_t == b) & (y_t == 0))]:
            out[(name, label)] = covered[mask].mean() if mask.any() else np.nan
    return out


by_bin = pd.DataFrame([bin_coverage(cal, test) for cal, test in splits])
rows = {}
for name in ["low", "middle", "high"]:
    rows[name] = {label: f"{np.nanmean(by_bin[(name, label)]):.3f} ({np.nanpercentile(by_bin[(name, label)], 2.5):.3f} to "
                         f"{np.nanpercentile(by_bin[(name, label)], 97.5):.3f})" for label in ["all", "positives", "negatives"]}
print("Target coverage 0.90. Mean (2.5 to 97.5 percentile over repeats)")
print(pd.DataFrame(rows).T.to_string())
low_all = np.nanmean(by_bin[("low", "all")])
print(f"\nDoes the guarantee hold in the low-similarity bin? Mean coverage {low_all:.3f} against the target 0.90: "
      f"{'yes, on average' if low_all >= 0.90 - TOL else 'no, it is below the target on average'} "
      f"(range over repeats {np.nanpercentile(by_bin[('low', 'all')], 2.5):.3f} to {np.nanpercentile(by_bin[('low', 'all')], 97.5):.3f}). "
      "The guarantee covers all molecules together, not each bin.")

# %% [markdown]
# ## 6. Final thresholds on the full validation set
# For later use in screening. `null` means infinity (the set always contains that class).

# %%
def to_json(value):
    return None if np.isinf(value) else float(value)


thresholds_out = {}
for a in config.CONFORMAL_ALPHAS:
    for method, cc in METHODS.items():
        t = fit_conformal(p, y, a, cc)
        thresholds_out[f"{method}_alpha{a}"] = {"negative": to_json(t[0]), "positive": to_json(t[1]), "alpha": a,
                                                "class_conditional": cc, "n_cal": len(y)}
config.MODELS_DIR.mkdir(exist_ok=True)
with open(config.CONFORMAL_THRESHOLDS, "w") as f:
    json.dump({"model": "hybrid concat 5-seed ensemble", "score": "1 - probability of the true class",
               "thresholds": thresholds_out}, f, indent=2)
print(pd.DataFrame(thresholds_out).T[["alpha", "negative", "positive"]].to_string())
print("Saved", config.CONFORMAL_THRESHOLDS)

# %% [markdown]
# ## Findings
# - **Marginal conformal gets the overall coverage right but misses positives badly.** Overall coverage is on target on average
#   (0.953, 0.900, 0.798 for targets 0.95, 0.90, 0.80), but coverage of positives is only 0.653, 0.388 and 0.103. Positives are
#   rare and hard, so one global threshold spends the error budget on them.
# - **Class-conditional fixes this on average.** Coverage of positives 0.961, 0.917, 0.813 and of negatives 0.950, 0.898, 0.798.
#   The price is larger sets: mean size 1.21 at target 0.90 (21% of molecules get both labels), against 1.01 for marginal.
# - **A single split can miss the target.** Over 200 half-splits the overall coverage at target 0.90 ranges from 0.848 to 0.942,
#   and positives from 0.769 to 1.000. A single split misses by more than 0.01 in 36% of repeats overall and 26% for positives.
#   With about 38 positives per half, a guarantee that holds on average is not a guarantee for one calibration.
# - **Decision value (alpha 0.1, class-conditional).** 79% of molecules get a one-class set. Among them the error at threshold 0.5
#   is 9.8% (range 7.3% to 12.4%), against 3.9% (1.3% to 7.9%) for keeping the same share by plain probability confidence.
#   Conformal does **not** pick a better subset: the overlap is 80%, and the paired difference in error is +5.9 points (+2.0 to +9.9).
#   Reason: the class-conditional cut-offs on p are asymmetric (about 0.25 for negatives, 0.07 for positives on the full validation
#   set), so the "decided" molecules are not the ones farthest from 0.5. With the marginal method (symmetric) the subset is exactly
#   the plain-probability one (overlap 1.000), as expected. The "both" sets are the molecules with p between about 0.07 and 0.25;
#   their positive share (13.4%) is above the 12% base rate only slightly. What conformal adds is a coverage guarantee per class,
#   not a better ranking.
# - **Similarity bins (target 0.90).** Coverage in the low, middle and high bins is 0.872, 0.871 and 0.958 on average. The low bin is
#   below the target on average (range 0.803 to 0.932 includes the target in some repeats). The guarantee holds for all molecules
#   together, not for each bin, and the positives per bin are few (the high bin has about 11 in total), so the per-class numbers
#   are very noisy and no claim is made about them.
# - **Saved:** thresholds fitted on the full validation set for alpha 0.05, 0.1, 0.2, both methods, in
#   `models/conformal_thresholds.json` (class-conditional alpha 0.1: negative 0.248, positive 0.929).
# - **Limits.** 77 validation positives (about 38 per half). Validation was also used to choose the models and stopping, so
#   exchangeability between calibration and new data is only approximate; the real coverage is checked once on test at the end.
#   Test-set shift (scaffold split) may lower coverage compared with these random half-splits of validation.

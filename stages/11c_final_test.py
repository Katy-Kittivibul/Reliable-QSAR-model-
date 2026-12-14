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
# # Stage 11C: final test evaluation (frozen, run once)
# Everything is frozen: the scratch hybrid ensemble (`hybrid_final_seed0-4`), decision threshold 0.248, the conformal thresholds from
# validation (alpha 0.1), the similarity-bin rule of 7A, the Stage 9 settings, the 8A/8B XAI settings and the AhR SMARTS list. The settings
# and the written expectations are in PLAN.md (Stage 11C), written before this run. No refit, no new thresholds. Validation numbers
# are computed with the same functions and shown next to the test numbers (validation numbers are in-sample for the thresholds and
# the combined uncertainty score, so they are optimistic).
# Written expectations: (1) test ROC-AUC within about 0.04 of validation but with wide intervals; (2) class-conditional coverage for
# positives may fall below 0.9; (3) the hybrid will not clearly beat the unweighted logistic regression.

# %%
import hashlib
import json
import sys
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.decision import hits, interval, make_libraries, scaffold_groups, simulate, summarise
from src.graphs import heavy_atom_mol
from src.metrics import bootstrap_ci, brier, nll, paired_bootstrap_diff
from src.predict import gnn_models, hybrid_models, logistic_model
from src.splits import get_scaffold
from src.uq import (aurc, bootstrap_interval, decompose, ece, nearest_train_similarity, predict_members, predict_sets, risk_coverage,
                    set_summary, tercile_bins, wrong_prediction)
from src.xai import attribute_graphs, deletion_drops, enrichment, pattern_atoms

N, SEED = config.N_BOOTSTRAP, config.SEED
METRICS = {"ROC-AUC": roc_auc_score, "PR-AUC": average_precision_score, "NLL": nll, "Brier": brier, "ECE": ece}
HIGHER_BETTER = {"ROC-AUC", "PR-AUC"}
HEADLINE = {}  # name -> (validation, test), filled below for the summary table

# %% [markdown]
# ## 1. Test set check
# 619 molecules and 77 positives are expected. No Bemis-Murcko scaffold group (acyclic molecules are their own group) may be shared
# between test and train or val. The test graphs and labels are loaded here for the first and only time.

# %%
split_df = pd.read_csv(config.SPLIT_CSV)
target = pd.read_csv(config.TARGET_CSV).set_index("mol_id")
keys = {s: {get_scaffold(target.loc[m, "smiles"], m) for m in split_df.loc[split_df["split"] == s, "mol_id"]} for s in ("train", "val", "test")}
shared = {"test and train": keys["test"] & keys["train"], "test and val": keys["test"] & keys["val"], "val and train": keys["val"] & keys["train"]}
graphs = {s: torch.load(config.graphs_path(s), weights_only=False) for s in ("train", "val", "test")}
n_test, n_pos = len(graphs["test"]), int(sum(int(g.y) for g in graphs["test"]))
print(f"Test molecules: {n_test} (expected 619), positives: {n_pos} (expected 77) -> {'PASS' if (n_test, n_pos) == (619, 77) else 'FAIL'}")
print("Same molecules as split.csv:", {g.mol_id for g in graphs["test"]} == set(split_df.loc[split_df["split"] == "test", "mol_id"]))
for name, both in shared.items():
    print(f"Shared scaffold groups, {name}: {len(both)} -> {'PASS' if not both else 'FAIL'}")
assert (n_test, n_pos) == (619, 77) and not any(shared.values()), "stop: test set check failed"

# %% [markdown]
# ## 2. Predictions
# Hybrid: 5 seeds and the ensemble. Plain GNN ensemble (5 seeds). Unweighted logistic regression (train only). For validation the saved
# prediction files are used. Similarity = nearest-train Tanimoto (training molecules only). Epistemic and aleatoric from the entropy
# decomposition of the 5 members (7A).

# %%
morgan = np.load(config.MORGAN_NPZ, allow_pickle=True)
row_of = {m: i for i, m in enumerate(morgan["mol_id"])}
train_fps = morgan["fp"][[row_of[g.mol_id] for g in graphs["train"]]]
scaled = pd.read_csv(config.DESCRIPTORS_SCALED_CSV).set_index("mol_id").drop(columns="split")


def make_bundle(name, P, G, p_lr):
    g = graphs[name]
    ids = [x.mol_id for x in g]
    sim = nearest_train_similarity(morgan["fp"][[row_of[m] for m in ids]], train_fps)
    return {"name": name, "graphs": g, "ids": ids, "y": np.array([int(x.y) for x in g]), "P": P, "G": G, "lr": p_lr, "sim": sim,
            "smiles": [x.smiles for x in g]}


def saved_matrix(pattern, ids):
    return np.array([pd.read_csv(str(pattern).format(seed=s)).set_index("mol_id").loc[ids, "y_prob"].to_numpy() for s in config.FINAL_SEEDS])


val_ids = [g.mol_id for g in graphs["val"]]
val = make_bundle("val", saved_matrix(config.HYBRID_PRED, val_ids), saved_matrix(config.GNN_FINAL_PLAIN_PRED, val_ids),
                  pd.read_csv(config.VAL_PRED_BASELINE_UNWEIGHTED).set_index("mol_id").loc[val_ids, "y_prob"].to_numpy())
test_ids = [g.mol_id for g in graphs["test"]]
test = make_bundle("test", predict_members(hybrid_models(), graphs["test"]), predict_members(gnn_models(), graphs["test"]),
                   logistic_model().predict_proba(scaled.loc[test_ids])[:, 1])
D = {"val": val, "test": test}

total, aleatoric, epistemic = decompose(test["P"])
pd.DataFrame({"mol_id": test_ids, "label": test["y"], **{f"p_seed{s}": test["P"][i] for i, s in enumerate(config.FINAL_SEEDS)},
              "p_ensemble": test["P"].mean(axis=0), "epistemic": epistemic, "aleatoric": aleatoric,
              "similarity": test["sim"]}).to_csv(config.TEST_PRED_HYBRID, index=False)
print(f"Saved {config.TEST_PRED_HYBRID}")
for s in ("val", "test"):
    print(f"{s}: nearest-train similarity median {np.median(D[s]['sim']):.2f}, share below 0.40: {(D[s]['sim'] < config.SIMILARITY_MIN).mean():.1%}")

# %% [markdown]
# ## 3. Metrics with 95% bootstrap intervals (1000 resamples of molecules)
# Three models: hybrid ensemble, plain GNN ensemble, unweighted logistic regression. Test with interval, validation value next to it.

# %%
def models_of(d):
    return {"hybrid ensemble": d["P"].mean(axis=0), "GNN ensemble": d["G"].mean(axis=0), "LR unweighted": d["lr"]}


def with_ci(y, p, f):
    low, high = bootstrap_ci(y, p, f, N, SEED)
    return f"{f(y, p):.3f} ({low:.3f} to {high:.3f})"


rows = []
for name, p_test in models_of(test).items():
    p_val = models_of(val)[name]
    rows.append({"model": name, **{f"{m} test": with_ci(test["y"], p_test, f) for m, f in METRICS.items()},
                 **{f"{m} val": f"{f(val['y'], p_val):.3f}" for m, f in METRICS.items()}})
metric_table = pd.DataFrame(rows).set_index("model")
print(metric_table.filter(like="test").to_string())
print()
print(metric_table.filter(like="val").to_string())
for m, f in METRICS.items():
    HEADLINE[f"hybrid ensemble {m}"] = (f(val["y"], val["P"].mean(axis=0)), f(test["y"], test["P"].mean(axis=0)))

# %% [markdown]
# ### Paired bootstrap differences
# Hybrid ensemble minus the other model on the same resampled molecules. Better, worse or no clear difference by the 95% interval
# (for NLL, Brier and ECE lower is better).

# %%
def verdict(low, high, higher_better):
    good, bad = (low > 0, high < 0) if higher_better else (high < 0, low > 0)
    return "better" if good else "worse" if bad else "no clear difference"


p_hybrid = test["P"].mean(axis=0)
rows = []
for other, p_other in [("LR unweighted", test["lr"]), ("GNN ensemble", test["G"].mean(axis=0))]:
    for m, f in METRICS.items():
        diff, low, high = paired_bootstrap_diff(test["y"], p_hybrid, p_other, f, N, SEED)
        rows.append({"hybrid minus": other, "metric": m, "difference": f"{diff:+.3f}", "95% interval": f"{low:+.3f} to {high:+.3f}",
                     "verdict": verdict(low, high, m in HIGHER_BETTER)})
diff_table = pd.DataFrame(rows)
print(diff_table.to_string(index=False))
for r in rows:
    print(f"Hybrid vs {r['hybrid minus']}, {r['metric']}: {r['verdict']} (difference {r['difference']}, interval {r['95% interval']}).")

# %% [markdown]
# ### Single seeds
# Mean and standard deviation over the 5 members (not the ensemble).

# %%
rows = []
for kind, key in [("hybrid", "P"), ("GNN", "G")]:
    for split_name in ("test", "val"):
        d = D[split_name]
        rows.append({"model": kind, "split": split_name,
                     **{m: f"{np.mean([f(d['y'], p) for p in d[key]]):.3f} +/- {np.std([f(d['y'], p) for p in d[key]]):.3f}" for m, f in METRICS.items()}})
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# ## 4. Uncertainty
# Error = ensemble probability on the wrong side of 0.5. Scores: (a) 0.5 - |p - 0.5|; (c) epistemic alone; (d) combined = logistic
# regression on [total entropy, epistemic], **fitted on the validation errors only** and applied to test (so it is in-sample on val).
# Error-detection ROC-AUC, error rate keeping the 80% most confident, AURC (lower is better), error by similarity bin.

# %%
val_total, _, val_epi = decompose(val["P"])
combined = make_pipeline(StandardScaler(), LogisticRegression()).fit(np.column_stack([val_total, val_epi]),
                                                                     wrong_prediction(val["y"], val["P"].mean(axis=0)))


def uq_scores(d):
    p, (tot, _, epi) = d["P"].mean(axis=0), decompose(d["P"])
    return {"(a) 0.5 - |p - 0.5|": 0.5 - np.abs(p - 0.5), "(c) epistemic alone": epi,
            "(d) combined (fitted on val)": combined.predict_proba(np.column_stack([tot, epi]))[:, 1]}


def risk_at_keep(y, p, score, keep=config.KEEP_CONFIDENT):
    return risk_coverage(y, p, score)[1][int(round(keep * len(y))) - 1]


S = {s: uq_scores(D[s]) for s in D}
p_ens = {s: D[s]["P"].mean(axis=0) for s in D}
wrong = {s: wrong_prediction(D[s]["y"], p_ens[s]) for s in D}
print(f"Wrong predictions: test {wrong['test'].sum()} of {n_test} ({wrong['test'].mean():.3f}); val {wrong['val'].sum()} of {len(val['y'])} ({wrong['val'].mean():.3f})")
rows = []
for name in S["test"]:
    y, p, sc = test["y"], p_ens["test"], S["test"][name]
    lo, hi = bootstrap_ci(wrong["test"], sc, roc_auc_score, N, SEED)
    r_lo, r_hi = bootstrap_interval(lambda yy, pp, ss: risk_at_keep(yy, pp, ss), N, SEED, y, p, sc)
    a_lo, a_hi = bootstrap_interval(aurc, N, SEED, y, p, sc)
    rows.append({"score": name, "error-detection ROC-AUC test": f"{roc_auc_score(wrong['test'], sc):.3f} ({lo:.3f} to {hi:.3f})",
                 "val": f"{roc_auc_score(wrong['val'], S['val'][name]):.3f}",
                 "error, keep 80% test": f"{risk_at_keep(y, p, sc):.3f} ({r_lo:.3f} to {r_hi:.3f})",
                 "val ": f"{risk_at_keep(val['y'], p_ens['val'], S['val'][name]):.3f}",
                 "AURC test": f"{aurc(y, p, sc):.4f} ({a_lo:.4f} to {a_hi:.4f})", "val  ": f"{aurc(val['y'], p_ens['val'], S['val'][name]):.4f}"})
print(pd.DataFrame(rows).to_string(index=False))
print(f"Error rate with no filtering: test {wrong['test'].mean():.3f}, val {wrong['val'].mean():.3f}")
HEADLINE["error-detection ROC-AUC (a)"] = tuple(roc_auc_score(wrong[s], S[s]["(a) 0.5 - |p - 0.5|"]) for s in ("val", "test"))
HEADLINE["error rate, keep 80% by (a)"] = tuple(risk_at_keep(D[s]["y"], p_ens[s], S[s]["(a) 0.5 - |p - 0.5|"]) for s in ("val", "test"))
HEADLINE["AURC by (a)"] = tuple(aurc(D[s]["y"], p_ens[s], S[s]["(a) 0.5 - |p - 0.5|"]) for s in ("val", "test"))

# %%
score_a = S["test"]["(a) 0.5 - |p - 0.5|"]
for name in ["(c) epistemic alone", "(d) combined (fitted on val)"]:
    diff, low, high = paired_bootstrap_diff(wrong["test"], S["test"][name], score_a, roc_auc_score, N, SEED)
    print(f"Error-detection ROC-AUC, {name} minus (a): {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f}) -> {verdict(low, high, True)}")

# %%
def bin_table(d):
    bins, w = tercile_bins(d["sim"], config.SIMILARITY_BINS), wrong_prediction(d["y"], d["P"].mean(axis=0))
    rows = []
    for b, label in enumerate(["low", "middle", "high"]):
        m = bins == b
        low, high = bootstrap_interval(np.mean, N, SEED, w[m])
        rows.append({"bin": f"{label} ({d['sim'][m].min():.2f} to {d['sim'][m].max():.2f})", "molecules": int(m.sum()), "positives": int(d["y"][m].sum()),
                     "error rate": f"{w[m].mean():.3f} ({low:.3f} to {high:.3f})",
                     "ROC-AUC": f"{roc_auc_score(d['y'][m], d['P'].mean(axis=0)[m]):.3f}" if len(set(d["y"][m])) == 2 else "one class"})
    return pd.DataFrame(rows)


for s in ("test", "val"):
    print(f"\nError by nearest-train similarity bin ({s}; bins are equal-count within the split)")
    print(bin_table(D[s]).to_string(index=False))

# %% [markdown]
# ## 5. Conformal prediction (saved validation thresholds, class-conditional, alpha 0.1)
# Coverage per class with 95% exact binomial (Clopper-Pearson) intervals. Target 0.90 per class. On validation the thresholds were
# fitted on the same molecules, so those rows are optimistic.

# %%
with open(config.CONFORMAL_THRESHOLDS) as f:
    thr = json.load(f)["thresholds"][f"class-conditional_alpha{config.CONFORMAL_ALPHA_DECISION}"]
THR = np.array([thr["negative"], thr["positive"]])
print(f"Thresholds: negative {THR[0]:.4f}, positive {THR[1]:.4f}")


def binom_text(k, n):
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return f"{k / n:.3f} ({ci.low:.3f} to {ci.high:.3f}), {int(k)}/{int(n)}"


SETS = {s: predict_sets(p_ens[s], THR) for s in D}
rows = []
for s in ("test", "val"):
    y, sets = D[s]["y"], SETS[s]
    covered = sets[np.arange(len(y)), y]
    summary = set_summary(sets, y)
    rows.append({"split": s, "coverage all": binom_text(covered.sum(), len(y)), "coverage positives": binom_text(covered[y == 1].sum(), (y == 1).sum()),
                 "coverage negatives": binom_text(covered[y == 0].sum(), (y == 0).sum()),
                 "only negative": f"{summary['singleton_negative']:.1%}", "only positive": f"{summary['singleton_positive']:.1%}",
                 "both": f"{summary['both']:.1%}", "empty": f"{summary['empty']:.1%}", "mean set size": f"{summary['mean_size']:.2f}"})
conformal_table = pd.DataFrame(rows).set_index("split")
print(conformal_table.T.to_string())
HEADLINE["conformal coverage, positives"] = tuple((SETS[s][np.arange(len(D[s]["y"])), D[s]["y"]])[D[s]["y"] == 1].mean() for s in ("val", "test"))
HEADLINE["conformal coverage, negatives"] = tuple((SETS[s][np.arange(len(D[s]["y"])), D[s]["y"]])[D[s]["y"] == 0].mean() for s in ("val", "test"))

# %%
rows = []
for s in ("test", "val"):
    bins, y = tercile_bins(D[s]["sim"], config.SIMILARITY_BINS), D[s]["y"]
    covered = SETS[s][np.arange(len(y)), y]
    for b, label in enumerate(["low", "middle", "high"]):
        m = bins == b
        rows.append({"split": s, "bin": label, "molecules": int(m.sum()), "coverage all": binom_text(covered[m].sum(), m.sum()),
                     "positives": binom_text(covered[m & (y == 1)].sum(), (m & (y == 1)).sum()) if (m & (y == 1)).any() else "-",
                     "negatives": binom_text(covered[m & (y == 0)].sum(), (m & (y == 0)).sum())})
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# ## 6. Budget decision (Stage 9, unchanged)
# k = 10 and 20, library of 200, 200 bootstrap pools x 50 libraries, six strategies plus the LR and oracle reference rows, same seeds.
# Strategy 5 stays and is degenerate: the class-conditional {positive} set is every molecule with p above 0.248, so the top k is always
# inside it and it equals strategy 2. The run on validation is repeated here so the two splits are directly comparable.

# %%
def strategies_for(d):
    p, std = d["P"].mean(axis=0), d["P"].std(axis=0)
    only_pos = predict_sets(p, THR)[:, 1] & ~predict_sets(p, THR)[:, 0]
    return {"1 random": (None, None, None), "2 top probability": (p, None, None),
            "3 probability, in domain (sim >= 0.40)": (p, d["sim"] >= config.SIMILARITY_MIN, None),
            "4 cautious (mean - 1 std)": (p - std, None, None), "5 probability, conformal {positive} (degenerate)": (p, only_pos, None),
            "6 cautious, max 2 per scaffold": (p - std, None, config.MAX_PER_SCAFFOLD),
            "ref: logistic regression": (d["lr"], None, None), "ref: oracle": (d["y"].astype(float), None, None)}


def run_budget(d):
    groups = scaffold_groups(d["smiles"], d["ids"])
    draws = make_libraries(len(d["y"]), config.LIBRARY_SIZE, config.DECISION_BOOTSTRAPS, config.LIBRARIES_PER_BOOTSTRAP, SEED)
    raw = simulate(d["y"], strategies_for(d), groups, d["sim"], config.BUDGETS, draws, SEED + 1)
    rate = np.array([[d["y"][lib].mean() for lib in libs] for _, libs in draws])
    return raw, rate, draws


budget = {s: run_budget(D[s]) for s in ("test", "val")}
raw, library_rate, draws = budget["test"]
pools = [pool for pool, _ in draws]
print(f"Test: {len(draws)} resamples x {config.LIBRARIES_PER_BOOTSTRAP} libraries; mean pool {np.mean([len(p) for p in pools]):.0f}; mean library positive rate {library_rate.mean():.4f}")

# %%
rows = []
for name in strategies_for(test):
    for k in config.BUDGETS:
        c = raw[(name, k)]
        s = summarise(c["hits"].ravel(), k, library_rate.ravel(), c["scaffolds"].ravel(), c["similarity"].ravel(), c["filled"].ravel())
        v = budget["val"][0][(name, k)]["hits"].mean()
        rows.append({"strategy": name, "k": k, "mean hits test": f"{s['mean hits']:.2f} ({s['low']:.0f} to {s['high']:.0f})", "val": f"{v:.2f}",
                     "enrichment": f"{s['enrichment']:.2f}", "scaffolds": f"{s['distinct scaffolds']:.1f}", "similarity": f"{s['mean similarity']:.2f}",
                     "fill share": f"{s['fill share']:.1%}"})
hits_table = pd.DataFrame(rows)
for k in config.BUDGETS:
    print(f"\nk = {k}")
    print(hits_table[hits_table["k"] == k].drop(columns="k").to_string(index=False))
    r = raw[("1 random", k)]["hits"].mean()
    print(f"Random check: mean hits {r:.3f} vs k x positive rate {k * library_rate.mean():.3f}")
for k in config.BUDGETS:
    HEADLINE[f"hits, top probability, k={k}"] = tuple(budget[s][0][("2 top probability", k)]["hits"].mean() for s in ("val", "test"))
    HEADLINE[f"hits, random, k={k}"] = tuple(budget[s][0][("1 random", k)]["hits"].mean() for s in ("val", "test"))
    HEADLINE[f"hits, logistic regression, k={k}"] = tuple(budget[s][0][("ref: logistic regression", k)]["hits"].mean() for s in ("val", "test"))

# %% [markdown]
# ### Paired differences against strategy 2 (top probability)
# Interval over the 200 pool resamples (each point is the mean difference over its 50 libraries). It describes this test set, not
# new data. Better or worse only if the 95% interval excludes 0.

# %%
BASE, rows = "2 top probability", []
for k in config.BUDGETS:
    for name in strategies_for(test):
        if name == BASE:
            continue
        d = raw[(name, k)]["hits"] - raw[(BASE, k)]["hits"]
        low, high = interval(d.mean(axis=1))
        rows.append({"k": k, "strategy": name, "mean difference": f"{d.mean():+.3f}", "95% interval": f"{low:+.3f} to {high:+.3f}",
                     "verdict": verdict(low, high, True)})
print(pd.DataFrame(rows).to_string(index=False))
same = all((raw[("5 probability, conformal {positive} (degenerate)", k)]["hits"] == raw[(BASE, k)]["hits"]).all() for k in config.BUDGETS)
print("Strategy 5 identical to strategy 2 (degenerate, as before):", same)

# %% [markdown]
# ### Second decision: which molecules can be skipped?
# Rule A: skip molecules whose conformal set is {negative}. Rule B: skip the same number with the lowest probability.

# %%
def skip_table_for(d):
    p, y = d["P"].mean(axis=0), d["y"]
    only_neg = predict_sets(p, THR)[:, 0] & ~predict_sets(p, THR)[:, 1]

    def stats(pool):
        n_skip = int(only_neg[pool].sum())
        lowest = pool[np.argsort(p[pool], kind="stable")[:n_skip]]
        return {"share": n_skip / len(pool), "A hidden": y[pool[only_neg[pool]]].sum() / y[pool].sum(), "B hidden": y[lowest].sum() / y[pool].sum()}
    return stats


stats_fn = skip_table_for(test)
per_pool = pd.DataFrame([stats_fn(pool) for pool in pools])
whole = stats_fn(np.arange(n_test))
for key, label in [("share", "skipped share"), ("A hidden", "A: true positives hidden"), ("B hidden", "B: true positives hidden")]:
    print(f"{label}: {whole[key]:.1%} ({per_pool[key].quantile(.025):.1%} to {per_pool[key].quantile(.975):.1%} over pool resamples)")
print(f"Plain sentence: skipping the {whole['share']:.0%} of test molecules with a confident-negative set hides {whole['A hidden']:.1%} of the true positives.")

# %% [markdown]
# ## 7. Explanations (settings as 8A and 8B)
# Integrated gradients (50 steps) for the 5 hybrid models on the test molecules. Deletion test with the seed-0 model: molecules with
# seed-0 p >= 0.5 and at least 6 heavy atoms, top-k versus 20 random draws, k = 20% of atoms. Pattern enrichment on ensemble-mean
# atom scores for the pre-registered patterns, molecules with a match and ensemble p >= 0.5, permutation null (1000), at least 10
# qualifying molecules for a claim. Validation values come from the scores saved in 8A and 8B.
# Pattern list: written from general knowledge of AhR ligand classes before the validation results, not verified against a review;
# any later additions are post hoc.

# %%
scores_by_seed = []
for seed, model in zip(config.FINAL_SEEDS, hybrid_models()):
    sc, _, rel = attribute_graphs(model, graphs["test"], config.IG_STEPS)
    scores_by_seed.append(sc)
    print(f"seed {seed}: completeness median relative error {np.median(rel):.4f} -> {'PASS' if np.median(rel) < config.COMPLETENESS_MAX_MEDIAN_ERROR else 'FAIL'}")
ens_scores = {"test": [np.mean([scores_by_seed[s][i] for s in range(5)], axis=0) for i in range(n_test)]}
seed0_scores = {"test": scores_by_seed[0]}


def read_scores(path, ids):
    table = pd.read_csv(path).sort_values(["mol_id", "atom_idx"])
    by_mol = {m: g["score"].to_numpy() for m, g in table.groupby("mol_id")}
    return [by_mol[m] for m in ids]


ens_scores["val"] = read_scores(config.XAI_ATOM_SCORES_ENSEMBLE, val_ids)
seed0_scores["val"] = read_scores(config.XAI_ATOM_SCORES, val_ids)

# %%
def deletion_test(d, split_name):
    """Eligible molecule indices and drops (top, random, lowest) for the seed-0 model."""
    n_atoms = np.array([g.num_nodes for g in d["graphs"]])
    eligible = np.where((d["P"][0] >= 0.5) & (n_atoms >= config.DELETION_MIN_ATOMS))[0]
    rng, model, sc = np.random.default_rng(SEED), hybrid_models()[0], seed0_scores[split_name]
    top = deletion_drops(model, d["graphs"], sc, eligible, "top", config.DELETION_FRACTION, rng)
    low = deletion_drops(model, d["graphs"], sc, eligible, "low", config.DELETION_FRACTION, rng)
    rand = deletion_drops(model, d["graphs"], sc, eligible, "random", config.DELETION_FRACTION, rng, config.DELETION_RANDOM_DRAWS)
    return eligible, top, rand, low


def mean_text(v):
    low, high = bootstrap_interval(np.mean, N, SEED, v)
    return f"{v.mean():+.3f} ({low:+.3f} to {high:+.3f})"


deletion = {s: deletion_test(D[s], s) for s in ("test", "val")}
rows = []
for s in ("test", "val"):
    eligible, top, rand, low = deletion[s]
    diff = top - rand
    d_low, d_high = bootstrap_interval(np.mean, N, SEED, diff)
    rows.append({"split": s, "molecules": len(eligible), "top-k atoms": mean_text(top), "random atoms": mean_text(rand), "lowest atoms": mean_text(low),
                 "top minus random": f"{diff.mean():+.3f} ({d_low:+.3f} to {d_high:+.3f})", "faithfulness test": "PASS" if d_low > 0 else "FAIL"})
print(pd.DataFrame(rows).to_string(index=False))
HEADLINE["deletion test, top minus random"] = tuple((deletion[s][1] - deletion[s][2]).mean() for s in ("val", "test"))

# %%
def chemistry(d, split_name):
    """Pre-registered pattern enrichment (8B rules). Returns the table, per-pattern verdict lines, mols and matches."""
    sc, p = ens_scores[split_name], d["P"].mean(axis=0)
    mols = [heavy_atom_mol(s) for s in d["smiles"]]
    assert all(m.GetNumAtoms() == g.num_nodes for m, g in zip(mols, d["graphs"])), "atom order must match the graph"
    matches = [pattern_atoms(m, config.AHR_PATTERNS, config.FUSED_AROMATIC_NAME, config.FUSED_AROMATIC_MIN_RINGS) for m in mols]
    matches = [{**m, "any pattern": set().union(*m.values())} for m in matches]
    rng, y, rows, lines = np.random.default_rng(SEED), d["y"], [], []
    for name in list(config.AHR_PATTERNS) + [config.FUSED_AROMATIC_NAME, "any pattern"]:
        has = np.array([len(m[name]) > 0 for m in matches])
        qualifying = np.where(has & (p >= 0.5))[0]
        observed = np.array([enrichment(sc[i], matches[i][name]) for i in qualifying])
        valid = np.isfinite(observed)
        row = {"pattern": name, "with match": int(has.sum()), "positive rate, matches": f"{y[has].mean():.3f} ({int(y[has].sum())}/{has.sum()})" if has.any() else "-",
               "positive rate, others": f"{y[~has].mean():.3f}", "qualifying (p>=0.5)": int(valid.sum()), "enrichment": "-", "null": "-"}
        if valid.sum() > 0:
            null_means = np.array([_null(sc[i], matches[i][name], rng) for i in qualifying[valid]]).mean(axis=0)
            low, high = bootstrap_interval(np.mean, N, SEED, observed[valid])
            n_low, n_high = np.percentile(null_means, [2.5, 97.5])
            row.update({"enrichment": f"{observed[valid].mean():.2f} ({low:.2f} to {high:.2f})", "null": f"{null_means.mean():.2f} ({n_low:.2f} to {n_high:.2f})"})
            call = ("enriched (interval above the null range)" if low > n_high else "depleted (interval below the null range)" if high < n_low
                    else "no clear difference from chance")
            lines.append(f"{name} ({valid.sum()} molecules): enrichment {row['enrichment']} vs null {row['null']} -> " +
                         (call if valid.sum() >= config.MIN_QUALIFYING else "too few molecules; no claim"))
        else:
            lines.append(f"{name}: no molecule with a match and p >= 0.5; no claim")
        rows.append(row)
    return pd.DataFrame(rows), lines, mols, matches


def _null(scores, matched, rng, n=config.ENRICHMENT_PERMUTATIONS):
    """Enrichment of n random permutations of one molecule's atom scores."""
    positive = np.clip(scores, 0, None)
    permuted = rng.permuted(np.tile(positive, (n, 1)), axis=1)
    return permuted[:, list(matched)].sum(axis=1) / positive.sum() / (len(matched) / len(scores))


chem = {s: chemistry(D[s], s) for s in ("test", "val")}
for s in ("test", "val"):
    print(f"\nPattern enrichment, {s}")
    print(chem[s][0].to_string(index=False))
    print("\n".join(chem[s][1]))
HEADLINE["enrichment, any pattern"] = tuple(float(chem[s][0].set_index("pattern").loc["any pattern", "enrichment"].split()[0]) for s in ("val", "test"))

# %% [markdown]
# ## 7b. Post hoc, not pre-registered: is the enrichment more than an aromatic-atom effect?
# Same as the 8B addendum, on the "any pattern" molecules (a match and ensemble p >= 0.5). Control (i): all aromatic atoms.
# Control (ii): aromatic atoms outside any matched pattern. Paired bootstrap of (pattern enrichment minus control enrichment).
# Not a main result.

# %%
d, (_, _, mols, matches) = D["test"], chem["test"]
qualifying = [i for i in range(n_test) if matches[i]["any pattern"] and p_ens["test"][i] >= 0.5]
aromatic = {i: {a.GetIdx() for a in mols[i].GetAtoms() if a.GetIsAromatic()} for i in qualifying}
pattern_e = np.array([enrichment(ens_scores["test"][i], matches[i]["any pattern"]) for i in qualifying])
for name, sets_ in [("(i) all aromatic atoms", [aromatic[i] for i in qualifying]),
                    ("(ii) aromatic atoms outside the patterns", [aromatic[i] - matches[i]["any pattern"] for i in qualifying])]:
    control_e = np.array([enrichment(ens_scores["test"][i], s) for i, s in zip(qualifying, sets_)])
    keep = np.isfinite(pattern_e) & np.isfinite(control_e)
    if keep.sum() < 2:
        print(f"{name}: too few molecules ({keep.sum()})")
        continue
    diff = pattern_e[keep] - control_e[keep]
    low, high = bootstrap_interval(np.mean, N, SEED, diff)
    print(f"{name}: {keep.sum()} molecules, pattern {pattern_e[keep].mean():.2f}, control {control_e[keep].mean():.2f}, "
          f"difference {diff.mean():+.2f} (95% interval {low:+.2f} to {high:+.2f})")

# %% [markdown]
# ## 8. Validation versus test, headline numbers
# Validation values for the conformal rows, the combined score and the thresholds are in-sample (optimistic).

# %%
headline = pd.DataFrame({k: {"validation": f"{v[0]:.3f}", "test": f"{v[1]:.3f}", "test minus validation": f"{v[1] - v[0]:+.3f}"} for k, v in HEADLINE.items()}).T
print(headline.to_string())
within = abs(HEADLINE["hybrid ensemble ROC-AUC"][1] - HEADLINE["hybrid ensemble ROC-AUC"][0]) <= 0.04
print(f"\nExpectation 1 (test ROC-AUC within about 0.04 of validation): {'met' if within else 'not met'}")
print(f"Expectation 2 (positive coverage below 0.90): {'met' if HEADLINE['conformal coverage, positives'][1] < 0.90 else 'not met'} "
      f"({HEADLINE['conformal coverage, positives'][1]:.3f})")
lr_rows = diff_table[diff_table["hybrid minus"] == "LR unweighted"]
print("Expectation 3 (hybrid not clearly better than LR): "
      f"{'met' if not (lr_rows['verdict'] == 'better').any() else 'not met'} (verdicts: " + ", ".join(f"{m} {v}" for m, v in zip(lr_rows['metric'], lr_rows['verdict'])) + ")")

# %% [markdown]
# ## 9. Frozen files check
# SHA256 of the frozen model files against `reports/frozen_hashes.txt` (written before the test run).

# %%
def sha256(path):
    return hashlib.sha256((config.ROOT / path).read_bytes()).hexdigest()


recorded = {line.split("*")[1].strip(): line.split()[0] for line in config.FROZEN_HASHES.read_text().splitlines() if line.strip()}
changed = [f for f in recorded if sha256(f) != recorded[f]]
for f in recorded:
    print(f"{'MATCH' if f not in changed else 'CHANGED'}  {f}")
print("Frozen files:", "all MATCH" if not changed and set(recorded) == set(config.FROZEN_FILES) else f"CHANGED {changed}")

# %% [markdown]
# ## 10. Figures

# %%
COLORS = {"hybrid ensemble": "#4C78A8", "GNN ensemble": "#F58518", "LR unweighted": "#54A24B"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
for name, p in models_of(test).items():
    fpr, tpr, _ = roc_curve(test["y"], p)
    prec, rec, _ = precision_recall_curve(test["y"], p)
    ax1.plot(fpr, tpr, color=COLORS[name], label=f"{name} ({roc_auc_score(test['y'], p):.3f})")
    ax2.plot(rec, prec, color=COLORS[name], label=f"{name} ({average_precision_score(test['y'], p):.3f})")
ax1.plot([0, 1], [0, 1], color="grey", linestyle="--")
ax2.axhline(test["y"].mean(), color="grey", linestyle="--")
ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test")
ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall, test")
for ax in (ax1, ax2):
    ax.legend(title="AUC", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "11c_roc_pr.png", dpi=150)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="perfect")
for name, p in models_of(test).items():
    bins = np.array_split(np.argsort(p), 10)
    ax.plot([p[b].mean() for b in bins], [test["y"][b].mean() for b in bins], marker="o", color=COLORS[name], label=name)
ax.set(xlabel="Mean predicted probability (10 equal-count bins)", ylabel="Observed share of actives", title="Reliability, test")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "11c_calibration.png", dpi=150)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for (name, score), color in zip(S["test"].items(), ["#4C78A8", "#F58518", "#54A24B"]):
    coverage, risk = risk_coverage(test["y"], p_ens["test"], score)
    ax.plot(coverage, risk, color=color, label=name)
ax.axhline(wrong["test"].mean(), color="grey", linestyle="--", label="no filtering")
ax.set(xlabel="Coverage (share of molecules kept, most confident first)", ylabel="Error rate among kept molecules", title="Risk-coverage, test")
ax.legend(fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "11c_risk_coverage.png", dpi=150)
plt.show()

# %%
names = list(strategies_for(test))
fig, axes = plt.subplots(1, len(config.BUDGETS), figsize=(12.5, 4.8), sharey=True)
for ax, k in zip(axes, config.BUDGETS):
    means = np.array([raw[(n, k)]["hits"].mean() for n in names])
    ranges = np.array([interval(raw[(n, k)]["hits"].ravel()) for n in names])
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, means, xerr=[means - ranges[:, 0], ranges[:, 1] - means], color=["#4C78A8" if n[0].isdigit() else "#BBBBBB" for n in names],
            error_kw={"ecolor": "#333333", "capsize": 3, "lw": 1})
    for yy, m in zip(ypos, means):
        ax.text(m + 0.15, yy + 0.32, f"{m:.2f}", fontsize=8, va="center")
    ax.set_yticks(ypos, names)
    ax.set(xlabel="true positives found (mean; bar 2.5 to 97.5 pct)", title=f"k = {k} of {config.LIBRARY_SIZE}")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Hits per strategy, test (grey = reference rows)")
fig.tight_layout()
fig.savefig(config.FIGURES / "11c_budget.png", dpi=130)
plt.show()

# %% [markdown]
# ## 11. Log
# Summary rows in `reports/trials.csv` (stage 11C; test metrics are written into the setting text, the val_ columns stay empty).

# %%
trials = pd.read_csv(config.TRIALS_CSV)
trials = trials[trials["stage"] != "11C"]
new = [{"stage": "11C", "model": name, "setting": "test;" + ";".join(f"{m}={f(test['y'], p):.4f}" for m, f in METRICS.items())}
       for name, p in models_of(test).items()]
pd.concat([trials, pd.DataFrame(new)], ignore_index=True).to_csv(config.TRIALS_CSV, index=False)
print(pd.DataFrame(new).to_string(index=False))

# %% [markdown]
# ## Findings (test, 619 molecules, 77 positives; run once, nothing changed after seeing results)
# - **Test set check: PASS.** 619 molecules, 77 positives, no scaffold group shared with train or val. All 13 frozen files MATCH their
#   recorded SHA256. The pattern list was written from general knowledge of AhR ligand classes before the validation results, not
#   verified against a review; any later additions are post hoc.
# - **Accuracy (hybrid ensemble).** ROC-AUC 0.872 (0.826 to 0.911) against 0.908 on validation (-0.036, inside the expected 0.04);
#   PR-AUC 0.580 (0.471 to 0.684) against 0.617; NLL 0.270 against 0.231; Brier 0.078 against 0.071; ECE 0.034 (0.020 to 0.057)
#   against 0.013. Calibration is worse than on validation (ECE and NLL), but the intervals are wide. Single seeds: ROC-AUC 0.869 +/- 0.004.
# - **Model comparison (paired bootstrap).** Hybrid minus logistic regression: ROC-AUC +0.026 (+0.002 to +0.052), so the hybrid is
#   better on ROC-AUC, with a lower bound barely above 0; PR-AUC, NLL, Brier and ECE show no clear difference. Hybrid minus plain GNN:
#   no clear difference on any metric (ROC-AUC -0.004, PR-AUC -0.047 with interval -0.122 to +0.026). **Expectation 3 was wrong**
#   (hybrid not clearly better than LR): on ROC-AUC the interval just excludes 0. This is one metric of five, not corrected for
#   multiple comparisons, so it is weak evidence. The plain GNN is as good as the hybrid here (its PR-AUC is higher by point estimate).
# - **Uncertainty.** Error-detection ROC-AUC of 0.5 - |p - 0.5| is 0.823 (0.772 to 0.870) against 0.882 on validation. Epistemic alone
#   0.793, not clearly different from the plain score (-0.029, -0.068 to +0.006); it adds nothing. The combined score (fitted on
#   validation) ranks the molecules exactly like the plain score (difference 0.000): the fitted weight on epistemic is too small to change the
#   order, so it is not a separate result (7A's version was cross-validated on the same set and differed). Keeping the 80% most
#   confident lowers the error rate from 0.099 to 0.057 (0.036 to 0.077), on validation 0.104 to 0.038. Filtering by confidence still
#   works, less well. AURC 0.028 against 0.019. Error by similarity (low / middle / high): 0.135, 0.087, 0.073 (validation 0.131, 0.126,
#   0.053): errors are highest at the lowest similarity, but intervals overlap.
# - **Conformal (alpha 0.1, thresholds from validation).** Coverage overall 0.872 (0.843 to 0.898), below the 0.90 target;
#   positives 0.857 (0.759 to 0.926, 66 of 77), negatives 0.875 (0.844 to 0.901). **Expectation 2 held** (positive coverage below 0.90),
#   but with 77 positives the interval still contains 0.90, so a miss is not shown for positives alone. By similarity bin the overall
#   coverage is 0.826 (0.767 to 0.875) in the low bin, 0.864 in the middle and 0.927 in the high bin: the guarantee does not hold
#   where molecules are least like the training set (distribution shift breaks exchangeability). Sets: 66.9% only negative, 18.7% only
#   positive, 14.4% both, 0% empty.
# - **Budget decision.** Top probability finds 7.64 (5 to 10) of 10 and 11.80 (7 to 16) of 20, against 1.24 and 2.49 for random;
#   the oracle finds 10.0 and 19.9. Enrichment 6.1 and 4.7. The logistic regression is not clearly different (-0.20, -0.45), strategies
#   3, 4 and 5 are not clearly different from the plain ranking (strategy 5 is identical to strategy 2, degenerate as before). Strategy 6
#   (scaffold cap) is worse at k = 20 (-1.47 hits, -2.52 to -0.60) and not clearly different at k = 10 (-0.34). The hit counts are as
#   good as on validation (7.19 and 11.73). Skipping the 67% of molecules with a confident-negative set hides 14.3% of the true
#   positives (9.3% to 20.4% over pool resamples), against 7.8% on validation: the skip rule is leakier than the rehearsal said.
# - **Explanations.** Completeness passes for all 5 seeds. Deletion test: PASS on 58 molecules; masking the top-k atoms drops the
#   probability by 0.127, random atoms 0.037, difference +0.089 (+0.078 to +0.102), as on validation (+0.086). Pattern enrichment:
#   the "any pattern" row (18 qualifying molecules) is enriched, 1.53 (1.37 to 1.68) against a null of 1.00 (0.90 to 1.10), as on validation
#   (1.38). Every single pattern has fewer than 10 qualifying molecules, so no pattern is claimed on its own; in particular benzimidazole,
#   the one pattern with a claim on validation, has only 1 test molecule. Descriptively, molecules with a match are positive in 25 of 42
#   (60%) against 9% for the rest.
# - **Post hoc (not pre-registered).** Against all aromatic atoms the pattern enrichment is higher by +0.10 (+0.03 to +0.19, 18
#   molecules); against aromatic atoms outside the patterns by +0.95 (+0.86 to +1.05, only 5 molecules). The margin over "any aromatic
#   atom" is small, as on validation. Not a main result.
# - **Written expectations.** (1) ROC-AUC within about 0.04 of validation: met (-0.036). (2) Positive coverage below 0.90: met (0.857), with
#   a wide interval. (3) Hybrid not clearly better than LR: not met on ROC-AUC (+0.026, +0.002 to +0.052).
# - **Limits.** 77 test positives, so every interval is wide. Test is mostly rare scaffolds (similarity below 0.40 for 30% of the
#   molecules), a harder split than a random one. The model, thresholds, similarity cut and all settings were chosen on validation, so
#   validation numbers are optimistic and the test numbers are the honest ones for this split. One scaffold split and one data source: the result
#   does not say how the model behaves on other chemical space (Stage 10 external test was skipped). Missing labels depend on the data
#   origin. The explanations describe the model, not toxicity; the pattern list is from general knowledge, not checked against a review.
#   The test set has now been opened: from here on nothing may be tuned on it.

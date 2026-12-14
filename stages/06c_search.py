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
# # Stage 6C: GNN search and final models
# Optuna TPE search (seed 42, 20 trials) over hidden size, depth, dropout and learning rate.
# Objective: mean validation NLL over 2 seeds. Simplicity rule: among trials within 0.005 NLL of the best,
# take the one with the fewest parameters. The rules were fixed before any result. Validation only, no test set.

# %%
import sys
import time
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.metrics import bootstrap_ci, brier, evaluate, nll, paired_bootstrap_diff
from src.models import GNN
from src.train import fit, predict_proba, set_seed

optuna.logging.set_verbosity(optuna.logging.WARNING)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

train_graphs = torch.load(config.graphs_path("train"), weights_only=False)
val_graphs = torch.load(config.graphs_path("val"), weights_only=False)
val_loader = DataLoader(val_graphs, batch_size=256, num_workers=0)
node_dim, edge_dim = train_graphs[0].x.shape[1], train_graphs[0].edge_attr.shape[1]


def build_model(settings, hetero=False):
    return GNN(node_dim, edge_dim, hidden=settings["hidden"], depth=settings["depth"],
               dropout=settings["dropout"], hetero=hetero).to(device)


def n_parameters(settings):
    return sum(p.numel() for p in build_model(settings).parameters())


def settings_text(s):
    return f"hidden={s['hidden']},depth={s['depth']},dropout={s['dropout']},lr={s['lr']:.5f}"


def train_model(settings, seed, hetero=False):
    """Train one GNN (stop on val NLL). Returns the model with its best weights and the history."""
    set_seed(seed)
    model = build_model(settings, hetero)
    return fit(model, train_graphs, val_graphs, lr=settings["lr"], seed=seed, hetero=hetero,
               stop_metric="nll", **config.SEARCH_TRAIN)

# %% [markdown]
# ## 1. Search
# Per trial: train with seeds 0 and 1, objective = mean of the two best-epoch validation NLL.
# The study is stored in `reports/optuna_gnn.db`, so an interrupted run resumes where it stopped.

# %%
def run_trial(trial):
    settings = {"hidden": trial.suggest_categorical("hidden", [64, 128, 256, 512]),
                "depth": trial.suggest_int("depth", 2, 5),
                "dropout": trial.suggest_float("dropout", 0.0, 0.4, step=0.1),
                "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True)}
    start, rows = time.time(), []
    for seed in config.SEARCH_SEEDS:
        _, history = train_model(settings, seed)
        rows.append(history.loc[history["val_loss"].idxmin()])  # best epoch by NLL
    best_rows = pd.DataFrame(rows)
    trial.set_user_attr("val_roc_auc", float(best_rows["val_roc_auc"].mean()))
    trial.set_user_attr("val_pr_auc", float(best_rows["val_pr_auc"].mean()))
    trial.set_user_attr("n_params", n_parameters(settings))
    trial.set_user_attr("seconds", time.time() - start)
    return float(best_rows["val_loss"].mean())


def trials_table(study):
    """One row per finished trial."""
    rows = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            rows.append({"trial": t.number, **t.params, "n_params": t.user_attrs["n_params"], "val_nll": t.value,
                         "val_roc_auc": t.user_attrs["val_roc_auc"], "val_pr_auc": t.user_attrs["val_pr_auc"],
                         "seconds": t.user_attrs["seconds"]})
    return pd.DataFrame(rows)


def update_trials_csv(stage, rows):
    """Replace the rows of this stage in reports/trials.csv (so re-runs never duplicate)."""
    trials = pd.read_csv(config.TRIALS_CSV)
    trials = trials[trials["stage"] != stage]
    pd.concat([trials, pd.DataFrame(rows)], ignore_index=True).to_csv(config.TRIALS_CSV, index=False)


def search_rows(table):
    return [{"stage": "6C", "model": "gnn", "setting": settings_text(r), "seed": "+".join(map(str, config.SEARCH_SEEDS)),
             "val_roc_auc": r["val_roc_auc"], "val_pr_auc": r["val_pr_auc"], "val_nll": r["val_nll"],
             "n_params": r["n_params"], "seconds": r["seconds"]} for r in table.to_dict("records")]


def report_progress(study, trial):
    table = trials_table(study)
    update_trials_csv("6C", search_rows(table))
    best = table["val_nll"].min()
    print(f"Trial {trial.number + 1:2}/{config.N_TRIALS}: {settings_text(trial.params)} | "
          f"NLL {trial.value:.4f} | {trial.user_attrs['seconds']:.0f}s | best so far {best:.4f}", flush=True)


config.REPORTS.mkdir(exist_ok=True)
study = optuna.create_study(study_name="gnn_6c", storage=f"sqlite:///{Path(config.SEARCH_DB).as_posix()}",
                            sampler=optuna.samplers.TPESampler(seed=42), pruner=optuna.pruners.NopPruner(),
                            direction="minimize", load_if_exists=True)
done = len(trials_table(study))
print(f"Trials already finished: {done}. Running {max(config.N_TRIALS - done, 0)} more.")
if done < config.N_TRIALS:
    study.optimize(run_trial, n_trials=config.N_TRIALS - done, callbacks=[report_progress])

# %% [markdown]
# ## 2. All trials, sorted by objective

# %%
table = trials_table(study).sort_values("val_nll").reset_index(drop=True)
update_trials_csv("6C", search_rows(table))
shown = table.copy()
shown["lr"] = shown["lr"].round(5)
print(shown.round(4).to_string())

# %% [markdown]
# **Figure:** validation NLL of each trial in order, with the best so far. Lower is better.

# %%
by_number = trials_table(study).sort_values("trial")
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(by_number["trial"], by_number["val_nll"], color="#4C78A8", label="trial")
ax.plot(by_number["trial"], by_number["val_nll"].cummin(), color="#F58518", label="best so far")
ax.set(xlabel="Trial", ylabel="Mean val NLL (2 seeds)", title="GNN search history")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
config.FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(config.FIGURES / "06c_search_history.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. Choose the final settings (simplicity rule)

# %%
def choose_settings(table):
    """Among trials within the margin of the best NLL, take the one with the fewest parameters."""
    best_nll = table["val_nll"].min()
    close = table[table["val_nll"] <= best_nll + config.SIMPLICITY_MARGIN]
    return close.sort_values(["n_params", "val_nll"]).iloc[0], best_nll, len(close)


chosen, best_nll, n_close = choose_settings(table)
SETTINGS = {"hidden": int(chosen["hidden"]), "depth": int(chosen["depth"]),
            "dropout": float(chosen["dropout"]), "lr": float(chosen["lr"])}
best_row = table.iloc[0]
print(f"The best trial has NLL {best_nll:.4f} ({int(best_row['n_params']):,} parameters). {n_close} trial(s) are within "
      f"{config.SIMPLICITY_MARGIN} of it. The one with the fewest parameters is trial {int(chosen['trial'])}: "
      f"{settings_text(SETTINGS)}, NLL {chosen['val_nll']:.4f}, {int(chosen['n_params']):,} parameters.")
print("Chosen settings:", SETTINGS)

# %% [markdown]
# ## 4. Final models: plain and hetero GNN, seeds 0 to 4
# Same training settings as the search (patience 10, max 80 epochs). Weights and validation predictions are saved per seed.

# %%
def run_final(hetero):
    kind = "hetero" if hetero else "plain"
    runs = []
    for seed in config.FINAL_SEEDS:
        model, history = train_model(SETTINGS, seed, hetero)
        ids, y, prob, sigma = predict_proba(model, val_loader, hetero)
        torch.save(model.state_dict(), config.MODELS_DIR / f"gnn_final_{kind}_seed{seed}.pt")
        pred = pd.DataFrame({"mol_id": ids, "y_true": y, "y_prob": prob})
        if hetero:
            pred["sigma"] = sigma
        pred.to_csv(config.REPORTS / f"val_pred_gnn_final_{kind}_seed{seed}.csv", index=False)
        scores = evaluate(y, prob)
        runs.append({"seed": seed, "best_epoch": int(history.loc[history["val_loss"].idxmin(), "epoch"]),
                     "val_roc_auc": scores["roc_auc"], "val_pr_auc": scores["pr_auc"],
                     "val_nll": nll(y, prob), "val_brier": brier(y, prob), "ids": ids, "y": y, "prob": prob})
        print(f"{kind} seed {seed}: ROC-AUC {scores['roc_auc']:.3f} NLL {runs[-1]['val_nll']:.3f}", flush=True)
    return runs


config.MODELS_DIR.mkdir(exist_ok=True)
final = {"plain": run_final(hetero=False), "hetero": run_final(hetero=True)}

# %%
METRIC_COLUMNS = ["val_roc_auc", "val_pr_auc", "val_nll", "val_brier"]
summary = {}
for kind, runs in final.items():
    per_seed = pd.DataFrame(runs)[["seed", "best_epoch"] + METRIC_COLUMNS]
    print(f"\n{kind} GNN, per seed")
    print(per_seed.round(3).to_string(index=False))
    summary[kind] = {m: f"{per_seed[m].mean():.3f} +/- {per_seed[m].std():.3f}" for m in METRIC_COLUMNS}
print("\nMean +/- std over 5 seeds")
print(pd.DataFrame(summary).T.to_string())

update_trials_csv("6C-final", [
    {"stage": "6C-final", "model": "gnn" if kind == "plain" else "gnn_hetero", "setting": settings_text(SETTINGS),
     "seed": r["seed"], "val_roc_auc": r["val_roc_auc"], "val_pr_auc": r["val_pr_auc"], "val_nll": r["val_nll"],
     "n_params": n_parameters(SETTINGS)} for kind, runs in final.items() for r in runs])

# %% [markdown]
# ## 5. Ensembles and comparison with the baseline
# Each ensemble averages the 5 seed predictions. 95% bootstrap intervals, 1000 resamples.

# %%
def ensemble(runs):
    assert all(r["ids"] == runs[0]["ids"] for r in runs), "same molecules in the same order"
    return runs[0]["ids"], runs[0]["y"], np.mean([r["prob"] for r in runs], axis=0)


ids, y_val, p_plain_ens = ensemble(final["plain"])
_, _, p_hetero_ens = ensemble(final["hetero"])
baseline = pd.read_csv(config.VAL_PRED_BASELINE).set_index("mol_id").loc[ids]
assert (baseline["y_true"].to_numpy() == y_val).all(), "baseline labels must match"

MODELS = {"logistic regression baseline": baseline["y_prob"].to_numpy(),
          "plain GNN, seed 0": final["plain"][0]["prob"],
          "plain GNN, 5-seed ensemble": p_plain_ens,
          "hetero GNN, 5-seed ensemble": p_hetero_ens}
METRICS = {"ROC-AUC": roc_auc_score, "PR-AUC": average_precision_score, "NLL": nll, "Brier": brier}


def with_interval(prob, metric):
    low, high = bootstrap_ci(y_val, prob, metric, config.N_BOOTSTRAP, config.SEED)
    return f"{metric(y_val, prob):.3f} ({low:.3f} to {high:.3f})"


print(pd.DataFrame({name: {m: with_interval(p, f) for m, f in METRICS.items()} for name, p in MODELS.items()}).T.to_string())

# %% [markdown]
# ## 6. Paired bootstrap of differences
# Same resampled molecules for both models. For ROC-AUC and PR-AUC higher is better, for NLL lower is better.

# %%
def verdict(low, high, higher_is_better):
    """Plain sentence for the first model of a paired comparison."""
    if low > 0 or high < 0:
        first_is_better = (low > 0) == higher_is_better
        return "first model is better" if first_is_better else "first model is worse"
    return "no clear difference"


def compare(a_name, a_prob, b_name, b_prob):
    print(f"\n{a_name} minus {b_name}")
    for name, metric, higher in [("ROC-AUC", roc_auc_score, True), ("PR-AUC", average_precision_score, True), ("NLL", nll, False)]:
        diff, low, high = paired_bootstrap_diff(y_val, a_prob, b_prob, metric, config.N_BOOTSTRAP, config.SEED)
        print(f"  {name}: {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f}) -> {verdict(low, high, higher)}")


compare("plain ensemble", p_plain_ens, "baseline", MODELS["logistic regression baseline"])
compare("hetero ensemble", p_hetero_ens, "plain ensemble", p_plain_ens)

# %% [markdown]
# ## Findings
# - **The search surface is flat.** All 20 trials have mean val NLL between 0.2382 and 0.2553. The best trial (hidden 512, depth 3,
#   2.1 million parameters) came third and was never beaten in the next 17 trials. Seed-to-seed noise of a single run is about
#   0.005 NLL, so most differences between trials are not real.
# - **Decision (simplicity rule):** 8 trials were within 0.005 of the best NLL. The one with the fewest parameters is
#   hidden 64, depth 5, dropout 0.4, lr 0.00049, with 54,849 parameters (39 times smaller than the best trial) and search NLL 0.2427.
# - **The search estimate was optimistic.** The chosen settings scored 0.2427 in the search but 0.251 +/- 0.002 over 5 final seeds
#   (seeds 0 and 1 alone: 0.252 both). Picking the best of 20 noisy trials usually gives such a drop. The default settings of
#   Stage 6B (3 seeds, stopped on NLL) had 0.248, so the search did not find settings clearly better than the defaults. That is
#   fine for a reliability study: the model is small, stable across seeds, and not tuned to the validation set.
# - **Plain GNN, 5 seeds (mean +/- std):** ROC-AUC 0.889 +/- 0.003, PR-AUC 0.592 +/- 0.014, NLL 0.251 +/- 0.002, Brier 0.075 +/- 0.002.
# - **Hetero GNN, 5 seeds:** ROC-AUC 0.890 +/- 0.009, PR-AUC 0.582 +/- 0.037, NLL 0.250 +/- 0.010, Brier 0.075 +/- 0.003. The same
#   average as the plain GNN but much more variable: seeds 0 and 4 reached NLL 0.238 and 0.242, seeds 1 to 3 about 0.257. The earlier
#   3-seed impression that the hetero head is slightly better does not hold with these settings. A possible cause is early stopping
#   with patience 10 stopping the slower-training hetero model too soon (best epochs 8 to 47). Not tested.
# - **Ensembles (5 seeds averaged), val ROC-AUC / PR-AUC / NLL:** plain 0.893 / 0.605 / 0.245, hetero 0.896 / 0.610 / 0.242,
#   baseline 0.892 / 0.580 / 0.374, plain single seed 0 0.886 / 0.584 / 0.252. All intervals overlap heavily.
# - **Plain ensemble minus baseline:** ROC-AUC +0.002 (-0.020 to +0.023) and PR-AUC +0.025 (-0.051 to +0.107) show no clear
#   difference. NLL is -0.129 (-0.181 to -0.079), lower for the GNN. This NLL gap is mostly a calibration effect: the baseline was
#   trained with `class_weight="balanced"`, which shifts its probabilities upwards, so its NLL and Brier are not a fair
#   comparison of the models. A fair one needs the baseline recalibrated first (not done here). The only supported claim is that
#   the GNN's probabilities are better calibrated than the baseline as it was trained.
# - **Hetero ensemble minus plain ensemble:** ROC-AUC +0.002 (-0.003 to +0.008), PR-AUC +0.006 (-0.027 to +0.032), NLL -0.002
#   (-0.007 to +0.002). No clear difference on any measure.
# - **Bottom line for the project:** on validation the GNN ensemble and the descriptor baseline rank molecules equally well, so the
#   later reliability work (uncertainty, explanation) should be judged on how well it separates good from bad predictions,
#   not on a better score. The ensemble members are ready for Stage 7.

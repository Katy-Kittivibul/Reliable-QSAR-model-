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
# # Stage 6B: GNN training
# One GNN with the start values from PLAN section 3b, not tuned. Only train and validation graphs are loaded.
# The test set is not loaded anywhere in this stage.

# %%
import sys
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.metrics import bootstrap_ci, brier, evaluate, nll, paired_bootstrap_diff
from src.models import GNN, split_output
from src.train import bce_loss, fit, predict_proba, set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

train_graphs = torch.load(config.graphs_path("train"), weights_only=False)
val_graphs = torch.load(config.graphs_path("val"), weights_only=False)
node_dim, edge_dim = train_graphs[0].x.shape[1], train_graphs[0].edge_attr.shape[1]
print("Train graphs:", len(train_graphs), "| val graphs:", len(val_graphs), "| node dim", node_dim, "| edge dim", edge_dim)
print("Parameters (hetero off):", sum(p.numel() for p in GNN(node_dim, edge_dim, **config.GNN_DEFAULTS).parameters()))
print("Parameters (hetero on): ", sum(p.numel() for p in GNN(node_dim, edge_dim, hetero=True, **config.GNN_DEFAULTS).parameters()))


def make_model(hetero=False, **overrides):
    return GNN(node_dim, edge_dim, hetero=hetero, **{**config.GNN_DEFAULTS, **overrides}).to(device)


def report(name, passed):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

# %% [markdown]
# ## Test 1: shapes
# One batch through the model, with the hetero head off and on.

# %%
set_seed(config.SEED)
batch = next(iter(DataLoader(train_graphs, batch_size=8))).to(device)
for hetero in (False, True):
    model = make_model(hetero).eval()
    with torch.no_grad():
        output, embedding = model(batch), model.embed(batch)
    print(f"hetero={hetero}: output {tuple(output.shape)}, embedding {tuple(embedding.shape)}")
    if hetero:
        mu, sigma = split_output(output)
        print("  mu", tuple(mu.shape), "sigma", tuple(sigma.shape), "| sigma min", round(float(sigma.min()), 3))
report("shapes are [8, 1] and [8, 2], embedding [8, 512]",
       make_model(False)(batch).shape == (8, 1) and make_model(True)(batch).shape == (8, 2) and embedding.shape == (8, 512))

# %% [markdown]
# ## Test 2: overfit a tiny batch
# 32 train molecules (8 positive, 24 negative), no dropout, 300 steps. A working model can memorise them.

# %%
rng = np.random.default_rng(config.SEED)
positives = [g for g in train_graphs if g.y.item() == 1]
negatives = [g for g in train_graphs if g.y.item() == 0]
tiny = [positives[i] for i in rng.choice(len(positives), 8, replace=False)] + \
       [negatives[i] for i in rng.choice(len(negatives), 24, replace=False)]
tiny_batch = next(iter(DataLoader(tiny, batch_size=32))).to(device)

set_seed(config.SEED)
model = make_model(dropout=0.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=config.TRAIN_DEFAULTS["weight_decay"])
model.train()
for step in range(300):
    optimizer.zero_grad()
    loss = bce_loss(model(tiny_batch), tiny_batch.y, hetero=False)
    loss.backward()
    optimizer.step()
final_loss = loss.item()

model.eval()
with torch.no_grad():
    tiny_prob = torch.sigmoid(model(tiny_batch).squeeze(-1)).cpu().numpy()
tiny_auc = roc_auc_score(tiny_batch.y.cpu().numpy(), tiny_prob)
print(f"Final training loss: {final_loss:.4f} | ROC-AUC on these molecules (eval mode): {tiny_auc:.3f}")
test2_passed = final_loss < 0.05
report("overfit: final loss < 0.05", test2_passed)

# %% [markdown]
# ## Test 3: label shuffle
# Shuffle the train labels (not val), train 20 epochs. With no real signal, val ROC-AUC should sit near 0.5.
# The last epoch is used, so picking the best epoch cannot inflate the number.

# %%
shuffled = [g.clone() for g in train_graphs]
shuffled_labels = np.random.default_rng(config.SEED).permutation([g.y.item() for g in train_graphs])
for g, label in zip(shuffled, shuffled_labels):
    g.y = torch.tensor([float(label)])

shuffle_model, shuffle_history = fit(make_model(), shuffled, val_graphs, max_epochs=20, patience=100, seed=config.SEED,
                                     stop_metric="roc_auc")
last_auc = shuffle_history["val_roc_auc"].iloc[-1]
print(f"Val ROC-AUC after 20 epochs on shuffled labels: last epoch {last_auc:.3f} | "
      f"range over epochs {shuffle_history['val_roc_auc'].min():.3f} to {shuffle_history['val_roc_auc'].max():.3f}")
test3_passed = 0.40 <= last_auc <= 0.60
report("label shuffle: val ROC-AUC between 0.40 and 0.60", test3_passed)

# %%
if not (test2_passed and test3_passed):
    raise SystemExit("A sanity test failed. Stopping before the main run.")

# %% [markdown]
# ## Main run
# Defaults from PLAN section 3b: hidden 256, depth 3, dropout 0.1, lr 1e-3, AdamW, early stopping on val ROC-AUC. Plain BCE, seed 42.

# %%
torch.cuda.reset_peak_memory_stats()
model, history = fit(make_model(), train_graphs, val_graphs, seed=config.SEED, stop_metric="roc_auc",
                     **config.TRAIN_DEFAULTS)

best_epoch = int(history.loc[history["val_roc_auc"].idxmax(), "epoch"])
print(history.tail(6).round(4).to_string(index=False))
print(f"\nEpochs run: {len(history)} | best epoch: {best_epoch} | seconds per epoch: {history['seconds'].mean():.1f}")
print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

# %% [markdown]
# ## Validation results (95% bootstrap intervals, 1000 resamples)

# %%
val_loader = DataLoader(val_graphs, batch_size=256, num_workers=0)
val_ids, y_val, p_val, _ = predict_proba(model, val_loader, hetero=False)

METRICS = {"ROC-AUC": roc_auc_score, "PR-AUC": average_precision_score, "NLL": nll, "Brier": brier}


def metric_table(y, prob):
    rows = {}
    for name, metric in METRICS.items():
        low, high = bootstrap_ci(y, prob, metric, config.N_BOOTSTRAP, config.SEED)
        rows[name] = {"value": metric(y, prob), "ci_low": low, "ci_high": high}
    return pd.DataFrame(rows).T


gnn_table = metric_table(y_val, p_val)
print(gnn_table.round(3).to_string())

config.MODELS_DIR.mkdir(exist_ok=True)
pd.DataFrame({"mol_id": val_ids, "y_true": y_val, "y_prob": p_val}).to_csv(config.VAL_PRED_GNN, index=False)
torch.save(model.state_dict(), config.GNN_WEIGHTS)
print("Saved", config.VAL_PRED_GNN.name, "and", config.GNN_WEIGHTS.name)

# %% [markdown]
# ## Comparison with the descriptor baseline (paired bootstrap)
# Same resampled molecules for both models. Difference = GNN minus baseline.

# %%
baseline = pd.read_csv(config.VAL_PRED_BASELINE)
gnn_pred = pd.DataFrame({"mol_id": val_ids, "y_true": y_val, "y_prob": p_val})
joined = gnn_pred.merge(baseline, on="mol_id", suffixes=("_gnn", "_base"))
assert len(joined) == len(gnn_pred) == len(baseline), "same molecules required"
assert (joined["y_true_gnn"] == joined["y_true_base"]).all(), "labels must match"


def verdict(diff, low, high):
    if low > 0:
        return "GNN is better"
    if high < 0:
        return "GNN is worse"
    return "no clear difference"


for name, metric in [("ROC-AUC", roc_auc_score), ("PR-AUC", average_precision_score)]:
    diff, low, high = paired_bootstrap_diff(joined["y_true_gnn"], joined["y_prob_gnn"], joined["y_prob_base"],
                                            metric, config.N_BOOTSTRAP, config.SEED)
    print(f"{name}: GNN - baseline = {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f}) -> {verdict(diff, low, high)}")

# %% [markdown]
# ## Heteroscedastic head: one run, not tuned
# The head outputs a mean logit and a spread sigma. Training samples logits 20 times, prediction averages 100 samples.

# %%
# NOTE: this run used the OLD hetero loss (average of cross-entropy), which collapses sigma.
# The loss in src/train.py was fixed afterwards. See stages/06b2_hetero_fix.py for the corrected runs.
hetero_model, hetero_history = fit(make_model(hetero=True), train_graphs, val_graphs, seed=config.SEED,
                                   hetero=True, stop_metric="roc_auc", **config.TRAIN_DEFAULTS)
hetero_ids, y_h, p_h, sigma_h = predict_proba(hetero_model, val_loader, hetero=True)
hetero_table = metric_table(y_h, p_h)
print(f"Epochs run: {len(hetero_history)} | best epoch: {int(hetero_history.loc[hetero_history['val_roc_auc'].idxmax(), 'epoch'])}")
print(hetero_table.round(3).to_string())

wrong = (p_h >= 0.5) != (y_h == 1)
print(f"\nMean sigma, correct predictions: {sigma_h[~wrong].mean():.3f} (n={int((~wrong).sum())})")
print(f"Mean sigma, wrong predictions:   {sigma_h[wrong].mean():.3f} (n={int(wrong.sum())})")
pd.DataFrame({"mol_id": hetero_ids, "y_true": y_h, "y_prob": p_h, "sigma": sigma_h}).to_csv(config.VAL_PRED_GNN_HETERO, index=False)

# %% [markdown]
# ## Training curves
# **Figure:** train and validation loss (left) and validation ROC-AUC (right) for the main run.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
ax1.plot(history["epoch"], history["train_loss"], label="train loss", color="#4C78A8")
ax1.plot(history["epoch"], history["val_loss"], label="val loss (NLL)", color="#F58518")
ax2.plot(history["epoch"], history["val_roc_auc"], color="#54A24B")
ax2.axvline(best_epoch, ls=":", color="grey")
ax1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
ax2.set(xlabel="Epoch", ylabel="Val ROC-AUC", title=f"Validation ROC-AUC (best epoch {best_epoch})")
ax1.legend()
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(config.FIGURES / "06b_training_curves.png", dpi=150)
plt.show()

# %% [markdown]
# ## Log the runs

# %%
setting = "hidden={hidden},depth={depth},dropout={dropout},lr={lr}".format(**config.GNN_DEFAULTS, lr=config.TRAIN_DEFAULTS["lr"])


def trial_row(model_name, table):
    return {"stage": "6B", "model": model_name, "setting": setting, "seed": config.SEED,
            "val_roc_auc": table.loc["ROC-AUC", "value"], "val_pr_auc": table.loc["PR-AUC", "value"],
            "val_nll": table.loc["NLL", "value"]}


trials = pd.read_csv(config.TRIALS_CSV)
trials = trials[trials["stage"] != "6B"]  # so re-running does not duplicate rows
new_rows = pd.DataFrame([trial_row("gnn", gnn_table), trial_row("gnn_hetero", hetero_table)])
pd.concat([trials, new_rows], ignore_index=True).to_csv(config.TRIALS_CSV, index=False)
print(pd.read_csv(config.TRIALS_CSV).tail(3).round(3).to_string(index=False))

# %% [markdown]
# ## Findings
# - **All three sanity tests pass.** Shapes are right, the model memorises 32 molecules (loss 0.0000, ROC-AUC 1.000),
#   and with shuffled labels the last-epoch val ROC-AUC is 0.477. During those 20 epochs it swung between 0.20 and
#   0.65, so single-epoch validation numbers on this small set are very noisy.
# - **The GNN matches the descriptor baseline, it does not beat it.** Val ROC-AUC 0.886 (95% CI 0.849 to 0.921), PR-AUC 0.570,
#   NLL 0.273, Brier 0.079. Paired difference GNN minus baseline: ROC-AUC -0.005 (-0.027 to +0.016) and PR-AUC -0.010
#   (-0.076 to +0.063). Both intervals include 0, so there is no clear difference.
# - **Training is short and noisy.** The best epoch was 11 of 26. Train loss keeps falling while val loss stays around 0.26 to 0.31
#   and val ROC-AUC jumps by about 0.02 between epochs. Because the best epoch is picked on val, the reported val numbers
#   are slightly optimistic. Mean 2.4 s per epoch and 91 MiB peak GPU memory, so the 4 GB GPU is not a limit.
# - **A same-seed re-run is not identical.** A first run of the script (seed 42) gave ROC-AUC 0.889, PR-AUC 0.561, NLL 0.250 and
#   best epoch 9; this notebook run gave the numbers above. GPU scatter operations (max pooling) are not deterministic.
#   The differences (about 0.003 ROC-AUC, 0.01 PR-AUC, 0.02 NLL) are small next to the intervals, but 5-seed runs are needed
#   before any claim. Files and tables in this repo hold the notebook run.
# - **The heteroscedastic head works as code but sigma collapsed.** Val ROC-AUC 0.893, PR-AUC 0.598, NLL 0.246, close to the
#   plain model. Mean sigma is tiny (0.007 on correct, 0.026 on wrong predictions, 61 wrong). The ratio of 3.7 hints that sigma
#   is a bit larger where the model errs, but the values are too small to rely on. A likely reason: the cross-entropy is convex in
#   the logit, so adding noise always raises the loss and training pushes sigma towards 0. Not tuned, as planned.
# - **Next:** the GNN is a reasonable starting point. Whether a search (6C) or descriptors (6D) improve it should be judged
#   with the paired bootstrap, since val has only 77 positives.

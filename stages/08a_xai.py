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
# # Stage 8A: Attribution method and sanity checks
# Integrated gradients (written by hand) on the seed-0 hybrid model, validation molecules only, no test set.
# Path: from zeros to the real inputs, atom features and scaled descriptors together. Output: the logit.
# Pre-registered checks: completeness (median relative error below 5%), deletion faithfulness, randomisation.

# %%
import copy
import io
import sys
from pathlib import Path

print("Python:", sys.executable)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import spearmanr
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.graphs import heavy_atom_mol
from src.models import Hybrid
from src.uq import bootstrap_interval, predict_members
from src.xai import atom_scores, baseline_logit_difference, integrated_gradients, masked_probability

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N, SEED = config.N_BOOTSTRAP, config.SEED

# %% [markdown]
# ## 1. Model, data and integrated gradients (completeness check)
# Completeness: the attributions of a molecule should add up to (logit at the input) - (logit at the baseline).
# Relative error = |sum - difference| / |difference|.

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


def run_ig(model, steps):
    """IG for all validation molecules. Returns atom scores (list of arrays), descriptor attributions [N, 155], relative error [N]."""
    scores, attr_d, rel_error = [], [], []
    for batch in DataLoader(val_graphs, batch_size=128, num_workers=0):
        batch = batch.to(device)
        attr_x, attr_desc, delta = integrated_gradients(model, batch, steps)
        diff = baseline_logit_difference(model, batch)
        scores += [s.cpu().numpy() for s in atom_scores(attr_x, batch)]
        attr_d.append(attr_desc.cpu().numpy())
        rel_error.append((delta.abs() / diff.abs().clamp(min=1e-8)).cpu().numpy())
    return scores, np.concatenate(attr_d), np.concatenate(rel_error)


model = load_hybrid(config.XAI_SEED)
p0 = predict_members([model], val_graphs)[0]
scores, attr_desc, rel_error = run_ig(model, config.IG_STEPS)
steps_used = config.IG_STEPS


def report_completeness(rel_error, steps):
    median, p95 = np.median(rel_error), np.percentile(rel_error, 95)
    status = "PASS" if median < config.COMPLETENESS_MAX_MEDIAN_ERROR else "FAIL"
    print(f"{steps} steps: median relative error {median:.4f}, 95th percentile {p95:.4f} -> {status}")
    return status


if report_completeness(rel_error, steps_used) == "FAIL":
    scores, attr_desc, rel_error = run_ig(model, config.IG_STEPS_RETRY)
    steps_used = config.IG_STEPS_RETRY
    report_completeness(rel_error, steps_used)
print(f"{len(scores)} molecules attributed; {sum(len(s) for s in scores)} atoms in total.")

# %% [markdown]
# ## 2. Source split: atoms versus descriptors
# Per molecule: sum of the atom attributions and sum of the descriptor attributions (they add up to the logit change).

# %%
atom_sum = np.array([s.sum() for s in scores])
desc_sum = attr_desc.sum(axis=1)
split = pd.DataFrame({"atoms": atom_sum, "descriptors": desc_sum, "|atoms| share of |atoms|+|descriptors|":
                      np.abs(atom_sum) / (np.abs(atom_sum) + np.abs(desc_sum))})
print(split.describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())
print(f"\nThe atom part is the larger one (in absolute size) for {(np.abs(atom_sum) > np.abs(desc_sum)).mean():.0%} of molecules.")
print("Limit: the graph and descriptor branches encode overlapping information (for example aromatic ring count), "
      "so this split is not a measure of which source matters more.")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist([atom_sum, desc_sum], bins=40, label=["atoms", "descriptors"], color=["#4C78A8", "#F58518"])
ax.set(xlabel="Summed attribution per molecule (logit units)", ylabel="Molecules")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Faithfulness: deletion test
# Molecules with predicted probability at least 0.5 and at least 6 heavy atoms. k = max(1, round(0.2 * atoms)) atoms are set to
# the baseline (zero features). Drop in probability when masking (a) the top-k atoms by attribution, (b) k random atoms
# (mean of 20 draws), (c) the k atoms with the lowest attribution. PASS if (a) minus (b) is above 0 with the 95% interval excluding 0.

# %%
eligible = np.where((p0 >= 0.5) & (n_atoms >= config.DELETION_MIN_ATOMS))[0]
rng = np.random.default_rng(SEED)


def chosen_atoms(order_by, score, k):
    """Indices of the k atoms picked by the rule: top, low or random."""
    if order_by == "random":
        return rng.choice(len(score), k, replace=False)
    order = np.argsort(score, kind="stable")
    return order[::-1][:k] if order_by == "top" else order[:k]


def drops_for_chunk(indices, order_by, draws=1):
    """Mean drop in probability for the molecules in `indices` when k atoms are masked by the rule."""
    batch = Batch.from_data_list([val_graphs[i] for i in indices]).to(device)
    p_before = masked_probability(model, batch, torch.zeros(batch.num_nodes, dtype=torch.bool, device=device)).cpu().numpy()
    drops = np.zeros(len(indices))
    for _ in range(draws):
        mask = torch.zeros(batch.num_nodes, dtype=torch.bool)
        for j, i in enumerate(indices):
            k = max(1, round(config.DELETION_FRACTION * len(scores[i])))
            mask[batch.ptr[j].item() + chosen_atoms(order_by, scores[i], k)] = True
        drops += p_before - masked_probability(model, batch, mask.to(device)).cpu().numpy()
    return drops / draws


def deletion_drops(order_by, draws=1):
    return np.concatenate([drops_for_chunk(eligible[i:i + 64], order_by, draws) for i in range(0, len(eligible), 64)])


drop_top, drop_low = deletion_drops("top"), deletion_drops("low")
drop_random = deletion_drops("random", config.DELETION_RANDOM_DRAWS)


def mean_ci(values):
    low, high = bootstrap_interval(np.mean, N, SEED, values)
    return f"{values.mean():+.3f} ({low:+.3f} to {high:+.3f})"


def paired_ci(a, b):
    low, high = bootstrap_interval(lambda u, v: (u - v).mean(), N, SEED, a, b)
    return (a - b).mean(), low, high


print(f"Molecules in the test: {len(eligible)}")
print(pd.Series({"(a) top-k atoms": mean_ci(drop_top), "(b) k random atoms": mean_ci(drop_random),
                 "(c) k lowest atoms": mean_ci(drop_low)}, name="mean drop in probability (95% interval)").to_string())
for name, a, b in [("(a) minus (b)", drop_top, drop_random), ("(b) minus (c)", drop_random, drop_low)]:
    diff, low, high = paired_ci(a, b)
    print(f"{name}: {diff:+.3f} (95% interval {low:+.3f} to {high:+.3f})")
diff, low, high = paired_ci(drop_top, drop_random)
print("Faithfulness test:", "PASS" if low > 0 else "FAIL", "(top-k masking drops the probability more than random masking)" if low > 0
      else "(not shown: the interval includes 0 or is below it)")

# %% [markdown]
# ## 4. Randomisation sanity check
# Attributions of a model with random weights should not look like the trained model's. (i) only the final head is
# re-initialised; (ii) all layers are. Per molecule Spearman correlation with the trained model's atom scores.

# %%
def reinitialised(model, head_only):
    torch.manual_seed(SEED)
    clone = copy.deepcopy(model)
    for module in (clone.head if head_only else clone).modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    return clone.eval()


def per_molecule_spearman(other):
    out = [spearmanr(a, b).correlation if len(a) > 2 else np.nan for a, b in zip(scores, other)]
    return np.array(out, dtype=float)


correlations = {}
for name, head_only in [("(i) head re-initialised", True), ("(ii) all layers re-initialised", False)]:
    other_scores = run_ig(reinitialised(model, head_only), config.IG_STEPS)[0]
    correlations[name] = per_molecule_spearman(other_scores)
    c = correlations[name]
    print(f"{name}: median Spearman {np.nanmedian(c):+.2f}, 10th to 90th percentile {np.nanpercentile(c, 10):+.2f} to "
          f"{np.nanpercentile(c, 90):+.2f} ({np.isfinite(c).sum()} molecules)")
if np.nanmedian(correlations["(ii) all layers re-initialised"]) > 0.5:
    print("WARNING: attribution may reflect the input, not the model")

# %% [markdown]
# ## 5. Figure: attributions on example molecules
# Eight validation molecules with at least 6 heavy atoms: 3 confident true positives, 2 false negatives, 2 false positives and
# 1 confident true negative (the most confident cases of each kind). Red = pushes towards positive, blue = towards negative,
# colour strength scaled by the largest absolute atom attribution in each molecule.

# %%
def pick_examples():
    big = n_atoms >= config.DELETION_MIN_ATOMS
    def top(mask, key, n, reverse):
        idx = np.where(mask & big)[0]
        return list(idx[np.argsort(key[idx])[::-1 if reverse else 1][:n]])
    return ([(i, "true positive") for i in top((y == 1) & (p0 >= 0.5), p0, 3, True)]
            + [(i, "false negative") for i in top((y == 1) & (p0 < 0.5), p0, 2, False)]
            + [(i, "false positive") for i in top((y == 0) & (p0 >= 0.5), p0, 2, True)]
            + [(i, "true negative") for i in top((y == 0) & (p0 < 0.5), p0, 1, False)])


def draw(i):
    """PNG of molecule i with atoms coloured by attribution."""
    mol = heavy_atom_mol(val_graphs[i].smiles)
    assert mol.GetNumAtoms() == len(scores[i]), "atom order must match the graph"
    strength = (np.abs(scores[i]) / max(np.abs(scores[i]).max(), 1e-12)).astype(float)
    colors = {a: ((1.0, 1 - s, 1 - s) if scores[i][a] > 0 else (1 - s, 1 - s, 1.0)) for a, s in enumerate(strength)}
    drawer = rdMolDraw2D.MolDraw2DCairo(380, 300)
    drawer.DrawMolecule(mol, highlightAtoms=list(range(mol.GetNumAtoms())), highlightAtomColors=colors,
                        highlightAtomRadii={a: 0.4 for a in range(mol.GetNumAtoms())})
    drawer.FinishDrawing()
    return plt.imread(io.BytesIO(drawer.GetDrawingText()))


examples = pick_examples()
fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
for ax, (i, kind) in zip(axes.ravel(), examples):
    ax.imshow(draw(i))
    ax.set_title(f"{val_ids[i]}: {kind}\nlabel {y[i]}, probability {p0[i]:.2f}", fontsize=10)
    ax.axis("off")
for ax in axes.ravel()[len(examples):]:
    ax.axis("off")
fig.suptitle("Integrated gradients, seed-0 hybrid (red = towards positive, blue = towards negative)")
fig.tight_layout()
fig.savefig(config.FIGURES / "08a_atom_attribution_examples.png", dpi=130)
plt.show()
print(pd.DataFrame([{"mol_id": val_ids[i], "kind": k, "label": y[i], "probability": round(p0[i], 3), "atoms": n_atoms[i]}
                    for i, k in examples]).to_string(index=False))

# %% [markdown]
# ## 6. Descriptor attributions
# Mean absolute and mean signed attribution per descriptor over the 618 molecules (scaled descriptors; baseline = zeros = train mean).

# %%
names = [c for c in pd.read_csv(config.DESCRIPTORS_SCALED_CSV, nrows=1).columns if c not in ("mol_id", "split")]
assert len(names) == desc_dim
table = pd.DataFrame({"descriptor": names, "mean |attribution|": np.abs(attr_desc).mean(axis=0), "mean attribution": attr_desc.mean(axis=0)})
table["direction"] = np.where(table["mean attribution"] > 0, "towards positive", "towards negative")
table["in Stage 4 top 15"] = table["descriptor"].isin(config.STAGE4_TOP_DESCRIPTORS)
top15 = table.sort_values("mean |attribution|", ascending=False).head(15).reset_index(drop=True)
print(top15.round(4).to_string())
shared = [d for d in top15["descriptor"] if d in config.STAGE4_TOP_DESCRIPTORS]
print(f"\n{len(shared)} of the top 15 attributed descriptors are also in the Stage 4 univariate top 15: {', '.join(shared) or 'none'}.")
ranks = table["mean |attribution|"].rank(ascending=False)
print("Rank of each Stage 4 top descriptor by attribution:",
      {d: int(ranks[table['descriptor'] == d].iloc[0]) for d in config.STAGE4_TOP_DESCRIPTORS})

# %% [markdown]
# ## 7. Save atom scores

# %%
atom_table = pd.DataFrame([{"mol_id": val_ids[i], "atom_idx": a, "score": s} for i in range(len(scores)) for a, s in enumerate(scores[i])])
atom_table.to_csv(config.XAI_ATOM_SCORES, index=False)
print(f"Saved {len(atom_table)} atom scores for {atom_table['mol_id'].nunique()} molecules to {config.XAI_ATOM_SCORES}")

# %% [markdown]
# ## Findings
# - **Completeness: PASS.** With 50 steps the median relative error of (attribution sum vs logit difference) is 0.23% and the 95th
#   percentile 3.9%, so the attributions add up to the logit change (threshold: median below 5%).
# - **Source split.** The atom attributions sum to +1.07 on average and the descriptor attributions to -3.84. The atom part is the
#   larger one in only 22% of molecules. Both depend on the zero baseline (no atoms and the train-mean descriptors), whose logit is
#   low, so these sums partly describe the baseline. The two branches encode overlapping information (for example aromatic ring count),
#   so this split is **not** a measure of which source matters more.
# - **Faithfulness (deletion test): PASS** on 55 molecules (predicted probability at least 0.5, at least 6 heavy atoms). Mean drop in
#   probability: top-k atoms +0.119 (+0.105 to +0.133), k random atoms +0.033 (+0.029 to +0.037), k lowest atoms -0.011 (-0.017 to
#   -0.006). Top-k minus random +0.086 (+0.074 to +0.097); random minus lowest +0.044 (+0.037 to +0.052). Removing the atoms the
#   method calls important changes the prediction more than removing random atoms. This shows the attributions say something about
#   this model; it does not show the model uses the same atoms as the real chemistry.
# - **Randomisation.** All layers re-initialised: median Spearman with the trained atom scores -0.15 (10th to 90th percentile -0.51
#   to +0.28), as expected near 0, so no warning. Head only re-initialised: median -0.57 (-0.87 to +0.07). This is not near zero. A
#   strong negative value fits a random head that points the opposite way while the shared encoder still decides which atoms matter,
#   but that explanation was not tested here (for example with absolute scores). Read it as: the attribution depends on the learned
#   head (it changes a lot), and with all weights random it is unrelated to the trained one.
# - **Figure** (`reports/figures/08a_atom_attribution_examples.png`): in the 3 confident true positives (aminofluorene,
#   thiazole-phenyl-aniline, an aminoacridinium) the ring-fusion atoms are strongest red. The false positives (aminothiazole
#   phenyl, a fluoranthene) look the same as true positives, so the explanation shows what the model reacts to, not whether it is
#   right. The confident true negative (a betaine) is blue on the nitrogen end. Colour is scaled per molecule, so a strong colour in
#   a confident negative is relative. These are 8 chosen examples, not a test.
# - **Descriptors.** Top by mean |attribution|: BCUT2D_LOGPHI 0.284, FractionCSP3 0.255, SlogP_VSA10 0.254, SMR_VSA10 0.234, PEOE_VSA9
#   0.223. Three of the top 15 are also in the Stage 4 univariate top 15 (FractionCSP3 rank 2, SMR_VSA10 rank 4, NumAromaticCarbocycles
#   rank 12); NumAromaticRings is rank 19. So the model's descriptor use overlaps partly with the simple ring and shape descriptors,
#   but not mainly. The mean signed attributions are small and mostly negative (they depend on the baseline), so the "direction"
#   column is weak and is not read as a rule.
# - **Limits.** One model (seed 0); stability over seeds is 8B. Only 55 molecules in the deletion test (validation has 77 positives).
#   The baseline (zeros) is not a natural molecule. Attributions describe the model, not toxicity. The chemistry check is
#   pre-registered and done in 8B.

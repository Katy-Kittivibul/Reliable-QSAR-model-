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
# # Stage 6A: Graphs
# One graph per molecule, with the NR-AhR label and the scaled descriptor vector attached.
# Nothing is trained here.

# %% [markdown]
# ## 1. Environment check

# %%
import sys
from pathlib import Path

import torch

print("Python:", sys.executable)
print("Torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)")

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

# Works when run from the project root, or from stages/ or notebooks/
root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))

from src import config
from src.graphs import smiles_to_graph

RDLogger.DisableLog("rdApp.*")
PARTS = ["train", "val", "test"]

# %% [markdown]
# ## 2. Build one graph per molecule

# %%
target = pd.read_csv(config.TARGET_CSV)
split = pd.read_csv(config.SPLIT_CSV)
scaled = pd.read_csv(config.DESCRIPTORS_SCALED_CSV)
for other in (split, scaled):
    assert (other["mol_id"] == target["mol_id"]).all(), "files must have the same molecule order"

desc_columns = [c for c in scaled.columns if c not in ("mol_id", "split")]
desc_values = scaled[desc_columns].to_numpy(dtype="float32")


def build_graph(i):
    graph = smiles_to_graph(target["smiles"][i], target["label"][i])
    graph.desc = torch.tensor(desc_values[i]).reshape(1, -1)
    graph.mol_id = target["mol_id"][i]
    graph.split = split["split"][i]
    return graph


graphs = [build_graph(i) for i in range(len(target))]
print("Graphs:", len(graphs), "| descriptor length:", len(desc_columns))

# %% [markdown]
# ## 3. Checks

# %%
def report(name, passed):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")


mols = [Chem.MolFromSmiles(s) for s in target["smiles"]]


def heavy_bond_count(mol):
    """Bonds between two heavy atoms (bonds to explicit hydrogens are not graph edges)."""
    return sum(b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1 for b in mol.GetBonds())


report("nodes = heavy atom count, every molecule",
       all(g.num_nodes == m.GetNumHeavyAtoms() for g, m in zip(graphs, mols)))
report("directed edges = 2 x heavy-atom bond count, every molecule",
       all(g.edge_index.shape[1] == 2 * heavy_bond_count(m) for g, m in zip(graphs, mols)))
report("no empty graph", all(g.num_nodes > 0 for g in graphs))
report("same node feature size for all graphs", len({g.x.shape[1] for g in graphs}) == 1)
report("same edge feature size for all graphs", len({g.edge_attr.shape[1] for g in graphs}) == 1)

label_of = dict(zip(target["mol_id"], target["label"]))
report("labels match tox21_target.csv", all(float(g.y) == label_of[g.mol_id] for g in graphs))

desc_of = scaled.set_index("mol_id")[desc_columns]
report("descriptors match descriptors_scaled.csv",
       all(np.allclose(g.desc.numpy()[0], desc_of.loc[g.mol_id].to_numpy(dtype="float32")) for g in graphs))
report("split matches split.csv", all(g.split == s for g, s in zip(graphs, split["split"])))

# %% [markdown]
# ## 4. Sizes

# %%
n_nodes = np.array([g.num_nodes for g in graphs])
n_edges = np.array([g.edge_index.shape[1] for g in graphs])
print("Node feature size:", graphs[0].x.shape[1])
print("Edge feature size:", graphs[0].edge_attr.shape[1])
print(f"Nodes per graph: mean {n_nodes.mean():.1f}, max {n_nodes.max()}")
print(f"Directed edges per graph: mean {n_edges.mean():.1f}, max {n_edges.max()}")

# %% [markdown]
# ## 5. Save by split

# %%
for name in PARTS:
    part = [g for g in graphs if g.split == name]
    torch.save(part, config.graphs_path(name))
    print(f"{name:6} {len(part):5} graphs -> {config.graphs_path(name).name}")

# %% [markdown]
# ## 6. Three examples
# **Figure:** three molecules with their node and directed edge counts, as a visual check.

# %%
rng = np.random.default_rng(config.SEED)
picks = rng.choice(len(graphs), 3, replace=False)
legends = [f"{graphs[i].mol_id}: {graphs[i].num_nodes} nodes, {graphs[i].edge_index.shape[1]} directed edges" for i in picks]
img = Draw.MolsToGridImage([mols[i] for i in picks], molsPerRow=3, subImgSize=(330, 260), legends=legends,
                           returnPNG=False)  # PIL image, so it also works inside Jupyter
config.FIGURES.mkdir(parents=True, exist_ok=True)
img.save(str(config.FIGURES / "06a_graph_examples.png"))
img

# %% [markdown]
# ## Findings
# - **All 8 checks pass.** 6185 graphs, one per molecule, with node count equal to the heavy atom count and
#   2 directed edges per bond. Labels, descriptors and split names match the source files.
# - **Feature sizes:** 31 numbers per atom, 6 per bond, and 155 scaled descriptors per graph for the hybrid model.
# - **Graph sizes:** 18.0 nodes and 37.4 directed edges on average. The largest graph has 132 nodes and 290 edges,
#   so batching is cheap on the 4 GB GPU.
# - **One fix was needed.** A deuterated molecule (TOX27823, `[2H]` written as explicit atoms) gave 13 nodes instead
#   of 10 heavy atoms. The graph builder now turns isotope hydrogens into implicit hydrogens, so graphs are heavy atoms only.
#   The edge check counts only bonds between heavy atoms.
# - **The "other" slots are never used.** No atom is outside the 9 elements, charges are -1, 0 or +1, degree is at most 4,
#   hydrogens at most 3 and hybridisation is SP, SP2 or SP3. This follows from the cleaning rules. At screening time
#   unusual atoms would fall into "other" or be clamped.
# - **Graphs are saved as lists of PyG `Data` objects.** Load them with `torch.load(path, weights_only=False)`.

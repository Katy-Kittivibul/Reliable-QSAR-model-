"""Predict NR-AhR probabilities for raw SMILES with the frozen hybrid ensemble (reused in Stage 10-lite)."""
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch_geometric.loader import DataLoader

from src import config
from src.data import clean_smiles
from src.features import compute_descriptors, transform
from src.graphs import smiles_to_graph
from src.models import GNN, Hybrid

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CACHE = {}


def _prep():
    if "prep" not in _CACHE:
        _CACHE["prep"] = joblib.load(config.PREPROCESSOR)
    return _CACHE["prep"]


def hybrid_models():
    """The 5 final hybrid models in eval mode (loaded once)."""
    if "hybrid" not in _CACHE:
        s, desc_dim = config.GNN_CHOSEN, len(_prep()["kept"])
        models = []
        for seed in config.FINAL_SEEDS:
            model = Hybrid(31, 6, desc_dim, hidden=s["hidden"], depth=s["depth"], dropout=s["dropout"],
                           desc_hidden=config.HYBRID_DESC_HIDDEN, **config.HYBRID_CHOSEN).to(DEVICE)
            model.load_state_dict(torch.load(str(config.HYBRID_WEIGHTS).format(seed=seed), map_location=DEVICE))
            models.append(model.eval())
        _CACHE["hybrid"] = models
    return _CACHE["hybrid"]


def gnn_models():
    """The 5 final plain GNN models in eval mode (loaded once)."""
    if "gnn" not in _CACHE:
        s, models = config.GNN_CHOSEN, []
        for seed in config.FINAL_SEEDS:
            model = GNN(31, 6, hidden=s["hidden"], depth=s["depth"], dropout=s["dropout"]).to(DEVICE)
            model.load_state_dict(torch.load(config.MODELS_DIR / f"gnn_final_plain_seed{seed}.pt", map_location=DEVICE))
            models.append(model.eval())
        _CACHE["gnn"] = models
    return _CACHE["gnn"]


def logistic_model():
    """Unweighted logistic regression on the scaled descriptors, fitted on train only (same settings as 6D)."""
    if "lr" not in _CACHE:
        desc = pd.read_csv(config.DESCRIPTORS_SCALED_CSV).set_index("mol_id")
        train_ids = desc.index[desc["split"] == "train"]
        labels = pd.read_csv(config.TARGET_CSV).set_index("mol_id").loc[train_ids, "label"]
        _CACHE["lr"] = LogisticRegression(C=config.UNWEIGHTED_LR_C, max_iter=2000, random_state=config.SEED).fit(
            desc.loc[train_ids].drop(columns="split"), labels)
    return _CACHE["lr"]


def make_graphs(clean_list):
    """Graphs with the scaled descriptor vector attached (train-only preprocessor)."""
    scaled, _ = transform(compute_descriptors(clean_list), _prep())
    graphs = []
    for smiles, row in zip(clean_list, scaled.to_numpy(dtype="float32")):
        graph = smiles_to_graph(smiles)
        graph.desc = torch.tensor(row).reshape(1, -1)
        graphs.append(graph)
    return graphs


@torch.no_grad()
def _member_probs(models, graphs):
    """Array [n_models, n_graphs] of probabilities."""
    loader = DataLoader(graphs, batch_size=256, num_workers=0)
    return np.array([torch.cat([torch.sigmoid(m(b.to(DEVICE)).squeeze(-1)).cpu() for b in loader]).numpy() for m in models])


def predict_smiles(smiles_list):
    """DataFrame: smiles_input, smiles_clean, clean_reason, p_ensemble, p_seed0..p_seed4 (NaN if cleaning fails)."""
    cleaned = [clean_smiles(s) for s in smiles_list]
    ok = [i for i, (c, r) in enumerate(cleaned) if c is not None]
    seed_cols = [f"p_seed{s}" for s in config.FINAL_SEEDS]
    out = pd.DataFrame({"smiles_input": list(smiles_list), "smiles_clean": [c for c, _ in cleaned], "clean_reason": [r for _, r in cleaned]})
    out[["p_ensemble"] + seed_cols] = np.nan
    if ok:
        P = _member_probs(hybrid_models(), make_graphs([cleaned[i][0] for i in ok]))
        out.loc[ok, seed_cols] = P.T
        out.loc[ok, "p_ensemble"] = P.mean(axis=0)
    return out


def predict_other_models(clean_list):
    """Plain GNN ensemble probability and unweighted logistic regression probability for clean SMILES."""
    scaled, _ = transform(compute_descriptors(clean_list), _prep())
    p_gnn = _member_probs(gnn_models(), [smiles_to_graph(s) for s in clean_list]).mean(axis=0)
    return p_gnn, logistic_model().predict_proba(scaled)[:, 1]

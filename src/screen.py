"""Screen new molecules with the frozen hybrid ensemble (Stage 10C). Same cleaning and features as training.

screen_smiles(list) returns, per molecule: score (ensemble probability), the 5 member probabilities, epistemic uncertainty,
conformal set (class-conditional, alpha 0.1), nearest-train similarity and domain flag, and the top key atoms.
Nothing is fitted here: model, thresholds and the similarity cut are the frozen ones.
"""
import json

import numpy as np
import pandas as pd

from src import config
from src.graphs import heavy_atom_mol
from src.predict import hybrid_models, make_graphs, predict_smiles
from src.features import morgan_fp
from src.uq import decompose, nearest_train_similarity, predict_sets
from src.xai import attribute_graphs

_CACHE = {}


def train_fingerprints():
    """Morgan bit arrays of the training molecules (loaded once)."""
    if "train_fps" not in _CACHE:
        morgan = np.load(config.MORGAN_NPZ, allow_pickle=True)
        train_ids = pd.read_csv(config.SPLIT_CSV).query("split == 'train'")["mol_id"]
        row_of = {m: i for i, m in enumerate(morgan["mol_id"])}
        _CACHE["train_fps"] = morgan["fp"][[row_of[m] for m in train_ids]]
    return _CACHE["train_fps"]


def conformal_thresholds():
    """[negative, positive] thresholds of the class-conditional conformal sets (alpha 0.1), saved on validation."""
    saved = json.load(open(config.CONFORMAL_THRESHOLDS))["thresholds"]["class-conditional_alpha0.1"]
    return np.array([saved["negative"], saved["positive"]])


def set_names(sets):
    """'{negative}', '{positive}', '{both}' or '{empty}' for each row of a boolean [N, 2] array."""
    names = {(True, False): "{negative}", (False, True): "{positive}", (True, True): "{both}", (False, False): "{empty}"}
    return [names[(bool(a), bool(b))] for a, b in sets]


def key_atoms(clean_list, n_atoms=config.KEY_ATOMS):
    """Top atoms by ensemble-mean integrated gradients (mean over the 5 seeds), as 'index:symbol' strings.
    Score = push towards 'active' (highest signed value). Describes the model, not the chemistry."""
    graphs = make_graphs(clean_list)
    per_seed = [attribute_graphs(model, graphs, config.IG_STEPS)[0] for model in hybrid_models()]
    out = []
    for i, smiles in enumerate(clean_list):
        scores = np.mean([s[i] for s in per_seed], axis=0)
        mol = heavy_atom_mol(smiles)
        top = np.argsort(-scores, kind="stable")[:n_atoms]
        out.append(" ".join(f"{a}:{mol.GetAtomWithIdx(int(a)).GetSymbol()}" for a in top))
    return out


def screen_smiles(smiles_list, with_key_atoms=True):
    """DataFrame, one row per input SMILES. Molecules that fail cleaning keep their clean_reason and NaN scores."""
    out = predict_smiles(smiles_list)
    ok = out["p_ensemble"].notna().to_numpy()
    seed_cols = [f"p_seed{s}" for s in config.FINAL_SEEDS]
    out["score"] = out["p_ensemble"]
    for col in ["epistemic", "similarity"]:
        out[col] = np.nan
    out["conformal_set"], out["in_domain"], out["key_atoms"] = None, None, None
    if ok.any():
        clean_ok = out.loc[ok, "smiles_clean"].tolist()
        P = out.loc[ok, seed_cols].to_numpy().T
        out.loc[ok, "epistemic"] = decompose(P)[2]
        out.loc[ok, "similarity"] = nearest_train_similarity(morgan_fp(clean_ok), train_fingerprints())
        out.loc[ok, "conformal_set"] = set_names(predict_sets(P.mean(axis=0), conformal_thresholds()))
        out.loc[ok, "in_domain"] = out.loc[ok, "similarity"] >= config.SIMILARITY_MIN
        if with_key_atoms:
            out.loc[ok, "key_atoms"] = key_atoms(clean_ok)
    cols = ["smiles_input", "smiles_clean", "clean_reason", "score"] + seed_cols + ["epistemic", "conformal_set", "similarity", "in_domain", "key_atoms"]
    return out[cols]


def screen_csv(path, column="smiles", with_key_atoms=True):
    """Screen the SMILES in one column of a CSV file."""
    return screen_smiles(pd.read_csv(path)[column].tolist(), with_key_atoms)

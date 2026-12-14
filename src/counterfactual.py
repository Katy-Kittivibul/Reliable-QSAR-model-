"""Counterfactual search (Stage 11B): small valid edits that flip the ensemble prediction."""
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs

from src import config
from src.data import clean_smiles
from src.features import morgan_bitvects, morgan_fp
from src.graphs import heavy_atom_mol
from src.predict import predict_smiles
from src.uq import nearest_train_similarity

_CACHE = {}


def _edit_attempts(smiles):
    """Every attempted edit as (edited RWMol, edit type, atom index). Atom indices follow heavy_atom_mol(smiles),
    the same order as the graph and the saved atom scores."""
    mol = heavy_atom_mol(smiles)
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        if atom.GetDegree() == 1 and not atom.IsInRing():  # (1) delete a terminal heavy atom
            rw = Chem.RWMol(mol)
            rw.RemoveAtom(i)
            yield rw, "delete", i
        for old, new in config.CF_SWAPS:  # (2) replace one atom
            if atom.GetSymbol() == old:
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(i).SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(new))
                yield rw, "swap", i
        if atom.GetSymbol() == "C" and atom.GetTotalNumHs() > 0:  # (3) add F, Cl, CH3, OH or NH2 to a carbon with a hydrogen
            for symbol in config.CF_ADD_GROUPS:
                rw = Chem.RWMol(mol)
                new_atom = rw.AddAtom(Chem.Atom(symbol))
                rw.AddBond(i, new_atom, Chem.BondType.SINGLE)
                yield rw, "add", i


def n_edit_attempts(smiles):
    return sum(1 for _ in _edit_attempts(smiles))


def _valid_smiles(rw):
    """Canonical SMILES of an edited molecule if RDKit sanitises it, it is one fragment and cleaning gives "ok"; else None."""
    try:
        Chem.SanitizeMol(rw)
        smiles = Chem.MolToSmiles(rw)
    except Exception:
        return None
    if "." in smiles:
        return None
    cleaned, reason = clean_smiles(smiles)
    return cleaned if reason == "ok" else None


def enumerate_edits(smiles):
    """Valid unique single edits of a molecule: list of (new_smiles, edit_type, edited_atom_index)."""
    original = clean_smiles(smiles)[0]
    found = {}
    for rw, edit_type, index in _edit_attempts(smiles):
        new = _valid_smiles(rw)
        if new is not None and new != original and new not in found:
            found[new] = (new, edit_type, index)
    return list(found.values())


def train_fingerprints():
    """Morgan bit arrays of the training molecules (loaded once)."""
    if "train_fps" not in _CACHE:
        morgan = np.load(config.MORGAN_NPZ, allow_pickle=True)
        train_ids = pd.read_csv(config.SPLIT_CSV).query("split == 'train'")["mol_id"]
        row_of = {m: i for i, m in enumerate(morgan["mol_id"])}
        _CACHE["train_fps"] = morgan["fp"][[row_of[m] for m in train_ids]]
    return _CACHE["train_fps"]


def tanimoto_to(original, smiles_list):
    fps = morgan_bitvects([original] + list(smiles_list))
    return np.array(DataStructs.BulkTanimotoSimilarity(fps[0], fps[1:]))


def score(original, candidates):
    """Add ensemble and member probabilities, Tanimoto to the original and nearest-train Tanimoto."""
    smiles = candidates["smiles"].tolist()
    scored = candidates.reset_index(drop=True).join(predict_smiles(smiles).drop(columns=["smiles_input", "smiles_clean", "clean_reason"]))
    scored["tanimoto"] = tanimoto_to(original, smiles)
    scored["nearest_train"] = nearest_train_similarity(morgan_fp(smiles), train_fingerprints())
    return scored


def search(smiles, target):
    """Level 1 = all valid single edits. Level 2 = all single edits of the 20 level-1 candidates closest to the target
    (target "to_inactive": lowest ensemble p; "to_active": highest). Returns all candidates, scored.
    Level 2 records only the first edit's type and atom (atom index in the original molecule)."""
    original = clean_smiles(smiles)[0]
    level1 = pd.DataFrame(enumerate_edits(smiles), columns=["smiles", "first_edit", "first_atom"])
    level1["n_edits"], level1["edit_types"] = 1, level1["first_edit"]
    level1 = score(original, level1)
    keep = level1.sort_values(["p_ensemble", "smiles"], ascending=[target == "to_inactive", True]).head(config.CF_LEVEL1_KEEP)
    rows, seen = [], set(level1["smiles"]) | {original}
    for _, parent in keep.iterrows():
        for new, edit_type, _ in enumerate_edits(parent["smiles"]):
            if new not in seen:
                seen.add(new)
                rows.append({"smiles": new, "first_edit": parent["first_edit"], "first_atom": parent["first_atom"],
                             "n_edits": 2, "edit_types": f"{parent['first_edit']}|{edit_type}"})
    if not rows:
        return level1
    return pd.concat([level1, score(original, pd.DataFrame(rows))], ignore_index=True)


def _succeeds(p, members, direction):
    t = config.get_decision_t()
    if direction == "to_inactive":
        return (p < t) & (np.asarray(members) < t).all(axis=-1)
    return (p >= 0.5) & (np.asarray(members) >= t).all(axis=-1)


MEMBER_COLUMNS = [f"p_seed{s}" for s in config.FINAL_SEEDS]


def is_success(row, direction):
    """to_inactive: candidate ensemble p and all 5 members below DECISION_T. to_active: ensemble p >= 0.5, all members >= DECISION_T."""
    return bool(_succeeds(row["p_ensemble"], row[MEMBER_COLUMNS].to_numpy(dtype=float), direction))


def success_mask(candidates, direction):
    """Vectorised is_success for a table of candidates."""
    return _succeeds(candidates["p_ensemble"].to_numpy(), candidates[MEMBER_COLUMNS].to_numpy(dtype=float), direction)


def plausible(row, threshold):
    """Nearest-train similarity of the candidate at least the threshold (25th percentile over validation molecules)."""
    return bool(row["nearest_train"] >= threshold)


def best_counterfactual(candidates, direction, threshold):
    """Successful and plausible candidate with the highest Tanimoto to the original (ties: fewer edits, then SMILES); None if none."""
    ok = candidates[success_mask(candidates, direction) & (candidates["nearest_train"].to_numpy() >= threshold)]
    if ok.empty:
        return None
    return ok.sort_values(["tanimoto", "n_edits", "smiles"], ascending=[False, True, True]).iloc[0]

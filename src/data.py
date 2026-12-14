"""Cleaning of SMILES. Reusable for training data and for new screening molecules."""
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from src import config

RDLogger.DisableLog("rdApp.*")  # failures are reported through the reason instead


def _elements(mol):
    return {atom.GetSymbol() for atom in mol.GetAtoms()}


def _keep_largest_fragment(mol):
    """Return (largest fragment, list of removed fragments).
    Ties in heavy atom count: the alphabetically first canonical SMILES wins."""
    fragments = Chem.GetMolFrags(mol, asMols=True)
    largest = min(fragments, key=lambda f: (-f.GetNumHeavyAtoms(), Chem.MolToSmiles(f)))
    removed = [f for f in fragments if f is not largest]
    return largest, removed


def _is_allowed_fragment(fragment):
    """A removed fragment is fine if it only has salt elements, or is a listed counter-ion."""
    return (not _elements(fragment) - config.SALT_ELEMENTS
            or Chem.MolToSmiles(fragment) in config.ALLOWED_REMOVED_FRAGMENTS)


def clean_smiles(smiles):
    """Clean one SMILES. Returns (clean_smiles or None, reason)."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None, "invalid"

    mol, removed = _keep_largest_fragment(mol)
    if not all(_is_allowed_fragment(f) for f in removed):
        return None, "removed_metal_fragment"

    mol = rdMolStandardize.Uncharger().uncharge(mol)

    elements = _elements(mol)
    if elements - config.ORGANIC_ELEMENTS or "C" not in elements:
        return None, "non_organic_element"
    if mol.GetNumHeavyAtoms() < config.MIN_HEAVY_ATOMS:
        return None, "too_small"

    reason = "ok_fragment_stripped" if removed else "ok"
    return Chem.MolToSmiles(mol), reason

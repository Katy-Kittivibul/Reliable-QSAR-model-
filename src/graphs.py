"""Molecule to graph: atom features, bond features, torch_geometric Data."""
import torch
from rdkit import Chem
from torch_geometric.data import Data

ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
DEGREES = [0, 1, 2, 3, 4, 5]
CHARGES = [-1, 0, 1]
HYDROGENS = [0, 1, 2, 3, 4]
HYBRIDISATIONS = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
BOND_FEATURE_SIZE = len(BOND_TYPES) + 2


def one_hot(value, choices, with_other=True):
    """One-hot list. A value not in choices goes to the last "other" slot (or is clamped into the last choice)."""
    index = choices.index(value) if value in choices else len(choices)
    size = len(choices) + (1 if with_other else 0)
    return [1.0 if i == min(index, size - 1) else 0.0 for i in range(size)]


def atom_features(atom):
    """31 numbers: element (10), degree (6), charge (4), hydrogens (5), hybridisation (4), aromatic, in ring."""
    return (one_hot(atom.GetSymbol(), ELEMENTS)
            + one_hot(atom.GetDegree(), DEGREES, with_other=False)
            + one_hot(atom.GetFormalCharge(), CHARGES)
            + one_hot(atom.GetTotalNumHs(), HYDROGENS, with_other=False)
            + one_hot(atom.GetHybridization(), HYBRIDISATIONS)
            + [float(atom.GetIsAromatic()), float(atom.IsInRing())])


def bond_features(bond):
    """6 numbers: bond type (4), conjugated, in ring."""
    return (one_hot(bond.GetBondType(), BOND_TYPES, with_other=False)
            + [float(bond.GetIsConjugated()), float(bond.IsInRing())])


def heavy_atom_mol(smiles):
    """Molecule without explicit hydrogens. Isotope hydrogens like [2H] become implicit too."""
    params = Chem.RemoveHsParameters()
    params.removeIsotopes = True
    return Chem.RemoveHs(Chem.MolFromSmiles(smiles), params)


def smiles_to_graph(smiles, y=None):
    """Graph of heavy atoms. Every bond becomes two directed edges."""
    mol = heavy_atom_mol(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    edges, edge_features = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        edges += [(i, j), (j, i)]
        edge_features += [features, features]

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous().reshape(2, -1)
    edge_attr = torch.tensor(edge_features, dtype=torch.float).reshape(-1, BOND_FEATURE_SIZE)
    y = None if y is None else torch.tensor([float(y)], dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, smiles=smiles)


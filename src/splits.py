"""Balanced scaffold split."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def get_scaffold(smiles, mol_id):
    """Bemis-Murcko scaffold SMILES. Acyclic molecules get their own group key."""
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smiles))
    return scaffold if scaffold else f"acyclic_{mol_id}"


def scaffold_split(df, fractions, seed):
    """Return a Series of "train", "val" or "test" per row of df (needs a "group" column).

    Groups larger than half the validation size go to train. The other groups
    are shuffled and filled into train, then val, then test.
    """
    n = len(df)
    n_train, n_val = round(n * fractions[0]), round(n * fractions[1])
    groups = list(df.groupby("group").indices.values())  # row positions per group

    big_limit = n_val / 2
    big = [g for g in groups if len(g) > big_limit]
    small = [g for g in groups if len(g) <= big_limit]
    np.random.default_rng(seed).shuffle(small)

    parts = {"train": [], "val": [], "test": []}
    for g in big:
        parts["train"].extend(g)
    for g in small:
        if len(parts["train"]) + len(g) <= n_train:
            parts["train"].extend(g)
        elif len(parts["val"]) + len(g) <= n_val:
            parts["val"].extend(g)
        else:
            parts["test"].extend(g)

    split = pd.Series(index=df.index, dtype=object)
    for name, rows in parts.items():
        split.iloc[rows] = name
    return split

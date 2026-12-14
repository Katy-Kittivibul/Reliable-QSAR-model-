"""Features: RDKit descriptors, Morgan fingerprints, and the descriptor preprocessor."""
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.preprocessing import StandardScaler

from src import config


# ---------- descriptors ----------

def _safe_value(function, mol):
    try:
        return function(mol)
    except Exception:
        return np.nan


def compute_descriptors(smiles_list):
    """All RDKit descriptors, one row per SMILES (same order). inf becomes NaN."""
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    data = {name: [_safe_value(function, m) for m in mols] for name, function in Descriptors.descList}
    return pd.DataFrame(data).replace([np.inf, -np.inf], np.nan)


# ---------- fingerprints ----------

def morgan_bitvects(smiles_list, radius=2, n_bits=2048):
    """Morgan fingerprints as RDKit objects (used for Tanimoto similarity)."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles_list]


def morgan_fp(smiles_list, radius=2, n_bits=2048):
    """Morgan fingerprints as a (molecules x n_bits) uint8 array."""
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.uint8)
    for row, bitvect in zip(fps, morgan_bitvects(smiles_list, radius, n_bits)):
        DataStructs.ConvertToNumpyArray(bitvect, row)
    return fps


# ---------- preprocessor ----------

def _drop_nan_columns(X):
    return X.columns[X.isna().mean() <= config.MAX_NAN_SHARE]


def _drop_constant_columns(X):
    def is_varied(column):
        values = column.dropna()
        top_share = values.value_counts(normalize=True).iloc[0]
        return values.var() >= config.MIN_VARIANCE and top_share <= config.MAX_SAME_VALUE_SHARE
    return [c for c in X.columns if is_varied(X[c])]


def _drop_correlated_columns(X):
    """Keep a column unless it is highly correlated with a column kept before it."""
    corr = X.corr().abs()
    kept = []
    for column in X.columns:
        if all(corr.loc[column, k] <= config.MAX_CORRELATION for k in kept):
            kept.append(column)
    return kept


def fit_preprocessor(X_train):
    """Fit all steps on TRAIN rows only. Returns a dict with everything transform needs."""
    n_start = X_train.shape[1]
    columns = _drop_nan_columns(X_train)
    n_after_nan = len(columns)
    columns = _drop_constant_columns(X_train[columns])
    n_after_constant = len(columns)
    columns = _drop_correlated_columns(X_train[columns])

    X = X_train[columns]
    medians = X.median()
    low, high = config.CLIP_PERCENTILES
    clip_low, clip_high = X.quantile(low / 100), X.quantile(high / 100)
    scaler = StandardScaler().fit(X.fillna(medians).clip(clip_low, clip_high, axis=1))
    return {
        "kept": list(columns), "medians": medians, "clip_low": clip_low, "clip_high": clip_high,
        "scaler": scaler,
        "dropped": {"nan": n_start - n_after_nan, "constant": n_after_nan - n_after_constant,
                    "correlated": n_after_constant - len(columns)},
    }


def transform(X, prep):
    """Fill NaN with train medians, clip, scale. Returns (scaled DataFrame, was_clipped Series)."""
    X = X[prep["kept"]].fillna(prep["medians"])
    clipped = X.clip(prep["clip_low"], prep["clip_high"], axis=1)
    was_clipped = (clipped != X).any(axis=1)
    scaled = pd.DataFrame(prep["scaler"].transform(clipped), index=X.index, columns=prep["kept"])
    return scaled, was_clipped

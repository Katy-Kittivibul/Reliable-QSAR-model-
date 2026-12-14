"""Integrated gradients (by hand), atom masking and substructure helpers for the hybrid model."""
import copy
import io

import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader


def _logit(model, batch, x, desc):
    """Logit [B] of the model with the given atom features and descriptors."""
    inputs = batch.clone()
    inputs.x, inputs.desc = x, desc
    return model(inputs).squeeze(-1)


def baseline_logit_difference(model, batch):
    """logit at the real input minus logit at the zero baseline, [B]."""
    model.eval()
    with torch.no_grad():
        return _logit(model, batch, batch.x, batch.desc) - _logit(model, batch, torch.zeros_like(batch.x), torch.zeros_like(batch.desc))


def integrated_gradients(model, batch, steps=50):
    """Joint path from zeros to (atom features, descriptors): both scaled by alpha together. Trapezoid rule.
    Returns atom attributions [n_atoms, node_dim], descriptor attributions [B, desc_dim], and
    delta [B] = sum of attributions minus the logit difference (0 if completeness holds)."""
    model.eval()
    x, desc = batch.x.detach(), batch.desc.detach()
    grad_x, grad_d = torch.zeros_like(x), torch.zeros_like(desc)
    for i, alpha in enumerate(torch.linspace(0, 1, steps + 1)):
        weight = 0.5 if i in (0, steps) else 1.0  # trapezoid
        xa, da = (alpha * x).requires_grad_(), (alpha * desc).requires_grad_()
        gx, gd = torch.autograd.grad(_logit(model, batch, xa, da).sum(), [xa, da])
        grad_x += weight * gx / steps
        grad_d += weight * gd / steps
    attr_x, attr_d = grad_x * x, grad_d * desc
    total = torch.zeros(batch.num_graphs, device=x.device).index_add_(0, batch.batch, attr_x.sum(dim=1)) + attr_d.sum(dim=1)
    return attr_x.detach(), attr_d.detach(), (total - baseline_logit_difference(model, batch)).detach()


def atom_scores(attr_x, batch):
    """Per-atom score (sum over feature dimensions), one tensor per molecule."""
    return list(torch.split(attr_x.sum(dim=1), torch.bincount(batch.batch, minlength=batch.num_graphs).tolist()))


@torch.no_grad()
def masked_probability(model, batch, atom_masks):
    """Probability [B] after setting the feature rows of masked atoms (bool [n_atoms]) to zero. Descriptors unchanged."""
    model.eval()
    x = batch.x.clone()
    x[atom_masks] = 0
    return torch.sigmoid(_logit(model, batch, x, batch.desc))


# ---- Stage 8B ----
def attribute_graphs(model, graphs, steps=50, batch_size=128):
    """IG for all graphs. Returns atom scores (list of arrays), descriptor attributions [N, desc_dim], relative completeness error [N]."""
    device = next(model.parameters()).device
    scores, attr_d, rel_error = [], [], []
    for batch in DataLoader(graphs, batch_size=batch_size, num_workers=0):
        batch = batch.to(device)
        attr_x, attr_desc, delta = integrated_gradients(model, batch, steps)
        diff = baseline_logit_difference(model, batch)
        scores += [s.cpu().numpy() for s in atom_scores(attr_x, batch)]
        attr_d.append(attr_desc.cpu().numpy())
        rel_error.append((delta.abs() / diff.abs().clamp(min=1e-8)).cpu().numpy())
    return scores, np.concatenate(attr_d), np.concatenate(rel_error)


def reinitialised(model, head_only, seed=42):
    """Copy of the model with the head (or all layers) re-initialised. Same seed as Stage 8A."""
    torch.manual_seed(seed)
    clone = copy.deepcopy(model)
    for module in (clone.head if head_only else clone).modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    return clone.eval()


def fused_aromatic_atoms(mol, min_rings=3):
    """Atoms in a fused aromatic ring system of at least min_rings rings (all-aromatic rings that share an atom are joined)."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in r)]
    groups = []  # each group: [set of atoms, number of rings]
    for ring in rings:
        touching = [g for g in groups if g[0] & ring]
        merged = [ring.union(*[g[0] for g in touching]), 1 + sum(g[1] for g in touching)]
        groups = [g for g in groups if g not in touching] + [merged]
    return set().union(*[g[0] for g in groups if g[1] >= min_rings]) if groups else set()


def pattern_atoms(mol, patterns, fused_name, min_rings=3):
    """Pattern name -> set of atom indices (union over all matches). The fused aromatic system is added under fused_name."""
    found = {name: {a for match in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts)) for a in match}
             for name, smarts in patterns.items()}
    found[fused_name] = fused_aromatic_atoms(mol, min_rings)
    return found


def enrichment(scores, matched):
    """(share of positive attribution on matched atoms) / (share of atoms that are matched). nan if there is no positive mass."""
    positive = np.clip(scores, 0, None)
    if positive.sum() == 0 or len(matched) == 0:
        return np.nan
    return (positive[list(matched)].sum() / positive.sum()) / (len(matched) / len(scores))


def topk_overlap(scores_a, scores_b, k=3):
    """Jaccard overlap of the top-k atoms of two score vectors."""
    a, b = set(np.argsort(scores_a, kind="stable")[::-1][:k]), set(np.argsort(scores_b, kind="stable")[::-1][:k])
    return len(a & b) / len(a | b)


def draw_attribution(mol, score, size=(380, 300)):
    """Image array of a molecule with atoms coloured by score (red = positive, blue = negative, scaled per molecule)."""
    strength = (np.abs(score) / max(np.abs(score).max(), 1e-12)).astype(float)
    colors = {a: ((1.0, 1 - s, 1 - s) if score[a] > 0 else (1 - s, 1 - s, 1.0)) for a, s in enumerate(strength)}
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    drawer.DrawMolecule(mol, highlightAtoms=list(range(mol.GetNumAtoms())), highlightAtomColors=colors,
                        highlightAtomRadii={a: 0.4 for a in range(mol.GetNumAtoms())})
    drawer.FinishDrawing()
    return plt.imread(io.BytesIO(drawer.GetDrawingText()))


def _chosen_atoms(rule, score, k, rng):
    """Indices of k atoms: the highest scores ("top"), the lowest ("low") or random."""
    if rule == "random":
        return rng.choice(len(score), k, replace=False)
    order = np.argsort(score, kind="stable")
    return order[::-1][:k] if rule == "top" else order[:k]


def deletion_drops(model, graphs, scores, indices, rule, fraction, rng, draws=1, chunk=64):
    """Drop in probability when k = max(1, round(fraction * atoms)) atoms are masked, per molecule in `indices` (same rule as 8A)."""
    device, out = next(model.parameters()).device, []
    for start in range(0, len(indices), chunk):
        idx = indices[start:start + chunk]
        batch = Batch.from_data_list([graphs[i] for i in idx]).to(device)
        before = masked_probability(model, batch, torch.zeros(batch.num_nodes, dtype=torch.bool, device=device)).cpu().numpy()
        drops = np.zeros(len(idx))
        for _ in range(draws):
            mask = torch.zeros(batch.num_nodes, dtype=torch.bool)
            for j, i in enumerate(idx):
                k = max(1, round(fraction * len(scores[i])))
                mask[batch.ptr[j].item() + _chosen_atoms(rule, scores[i], k, rng)] = True
            drops += before - masked_probability(model, batch, mask.to(device)).cpu().numpy()
        out.append(drops / draws)
    return np.concatenate(out)

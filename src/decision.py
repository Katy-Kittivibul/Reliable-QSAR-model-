"""Lab decision simulation helpers (Stage 9): picking k compounds, drawing libraries, summarising hits."""
import numpy as np

from src.splits import get_scaffold


def scaffold_groups(smiles, mol_ids):
    """Bemis-Murcko scaffold group per molecule, as integer codes. Each acyclic molecule is its own group."""
    keys = [get_scaffold(s, m) for s, m in zip(smiles, mol_ids)]
    return np.unique(keys, return_inverse=True)[1]


def pick_topk(scores, k, mask=None, fill=True, max_per_group=None, groups=None):
    """Indices of the k best scores, greedy in score order (ties: lower index first).

    mask: only molecules where mask is True are candidates. If fewer than k are picked and fill is True,
    the best remaining molecules (outside the mask) are added. max_per_group: at most this many picks per group.
    Returns (picked indices, whether a fill was needed).
    """
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    candidates = order if mask is None else order[np.asarray(mask)[order]]
    picked, counts = [], {}

    def take(indices):
        for i in indices:
            if len(picked) == k:
                return
            g = None if max_per_group is None else groups[i]
            if max_per_group is not None and counts.get(g, 0) >= max_per_group:
                continue
            picked.append(i)
            counts[g] = counts.get(g, 0) + 1

    take(candidates)
    filled = len(picked) < k and fill
    if filled:
        chosen = set(picked)
        take([i for i in order if i not in chosen])
    return np.array(picked, dtype=int), filled


def hits(y, picked):
    """Number of true positives among the picked molecules."""
    return int(np.asarray(y)[picked].sum())


def make_libraries(n_pool, lib_size, n_boot, n_lib, seed):
    """List of (pool, libraries). pool = unique molecules of one bootstrap resample of range(n_pool).
    libraries = array [n_lib, lib_size] of molecules drawn without replacement from that pool."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pool = np.unique(rng.integers(0, n_pool, n_pool))
        out.append((pool, np.array([rng.choice(pool, lib_size, replace=False) for _ in range(n_lib)])))
    return out


def interval(values):
    """2.5 to 97.5 percentile."""
    return tuple(np.percentile(values, [2.5, 97.5]))


def summarise(hits_per_draw, k, library_rate, n_scaffolds, similarity, filled):
    """One strategy at one k. All inputs are arrays with one entry per draw (library).
    Enrichment = mean hits / (k * mean library positive rate)."""
    low, high = interval(hits_per_draw)
    return {"mean hits": np.mean(hits_per_draw), "low": low, "high": high,
            "enrichment": np.mean(hits_per_draw) / (k * np.mean(library_rate)),
            "distinct scaffolds": np.mean(n_scaffolds), "mean similarity": np.mean(similarity), "fill share": np.mean(filled)}


def simulate(y, strategies, groups, similarity, k_list, draws, seed):
    """Run the strategies on the same libraries. strategies: name -> (scores or None for random, mask or None, max per group or None).
    Returns {(name, k): {"hits", "scaffolds", "similarity", "filled"}} with arrays [n_boot, n_lib]."""
    rng = np.random.default_rng(seed)
    shape = (len(draws), len(draws[0][1]))
    raw = {}
    for name, (scores, mask, cap) in strategies.items():
        for k in k_list:
            cell = {key: np.zeros(shape) for key in ("hits", "scaffolds", "similarity", "filled")}
            for b, (_, libs) in enumerate(draws):
                for j, library in enumerate(libs):
                    s = rng.random(len(library)) if scores is None else scores[library]
                    m = None if mask is None else mask[library]
                    picked, filled = pick_topk(s, k, m, True, cap, None if cap is None else groups[library])
                    picked = library[picked]
                    cell["hits"][b, j], cell["filled"][b, j] = hits(y, picked), filled
                    cell["scaffolds"][b, j], cell["similarity"][b, j] = len(set(groups[picked])), similarity[picked].mean()
            raw[(name, k)] = cell
    return raw

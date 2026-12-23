"""Second-stage graph recovery: select a prefix by conditional likelihood.

Assume uniform J=+1 and a known T. No edge count or graph family enters selection.
Only the first 75% of snapshots provide ranking features. A gap separates tuning
snapshots. Compare with a no-gap, all-M fixed threshold on the same new trajectories.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from .closure import probe
from .graph import Graph, network
from .invdata import correlation, snapshots
from .inverse import average_precision, load_pair, pair_infer, upper
from .io import config, store_npz, table


def select_prefix(scores, validation, T, seed):
    """Exact update of held-out pseudo-likelihood for all edge prefixes in O(M*N^2)."""
    n = scores.shape[0]
    s = validation.astype(float).T
    i, j = upper(n)
    order = np.lexsort((np.random.default_rng(seed).random(len(i)), -scores[i, j]))
    a, b = i[order], j[order]
    # Sum log(1+exp(-2*s_i*h_i)) at old and new fields for only two changed sites.
    margins = np.zeros_like(s)
    per_node = np.full(n, s.shape[1] * np.log(2.0))
    curve = np.empty(len(a) + 1)
    curve[0] = per_node.sum()
    for k, (u, v) in enumerate(zip(a, b), 1):
        sign = s[u] * s[v]
        margins[u] += sign
        margins[v] += sign
        updated = np.logaddexp(0.0, -2 * margins[[u, v]] / T).sum(axis=1)
        curve[k] = curve[k - 1] + (updated - per_node[[u, v]]).sum()
        per_node[[u, v]] = updated
    # Stable tie rule: prefer the smallest optimal prefix.
    k = int(np.flatnonzero(curve <= curve.min() + 1.0e-9)[0])
    keep = np.zeros(len(a), bool)
    keep[order[:k]] = True
    return keep, curve / s.size


def rank_and_select(model, states, T, seed):
    m = len(states)
    first = int(0.75 * m)
    start = first + max(2, int(0.02 * m))
    if start >= m:
        raise ValueError("too few observations")
    prob, _ = pair_infer(model, correlation(states[:first]), first)
    keep, loss = select_prefix(prob, states[start:], T, seed)
    return keep, prob, loss


def verify(cfg, models, out):
    torch.set_num_threads(1)
    g = network("karate")
    a, b = upper(g.n)
    true = g.adjacency()[a, b] > 0
    probe_t = 3.5
    ref = probe(g, probe_t)
    rows = []
    cache = {true.tobytes(): ref}
    for seed in cfg["seeds"]:
        model = load_pair(models / f"pair_{seed}.pt")
        for j, t in enumerate(cfg["inverse"]["temperatures"]):
            full = snapshots(g, t, max(cfg["inverse"]["sizes"]), 57_000_000 + seed * 100 + j)
            for m in cfg["inverse"]["sizes"]:
                s = full[:m]
                new, score, curve = rank_and_select(model, s, t, seed)
                p, _ = pair_infer(model, correlation(s), m)
                for name, choice, y in [("prefix", new, score), ("fixed", p[a, b] >= 0.5, p)]:
                    key = choice.tobytes()
                    if key not in cache:
                        cache[key] = probe(
                            Graph(g.n, np.column_stack((a[choice], b[choice]))), probe_t
                        )
                    rec = cache[key]
                    tp = (choice & true).sum()
                    fp = (choice & ~true).sum()
                    fn = (~choice & true).sum()
                    rows.append(
                        dict(
                            seed=seed,
                            T=t,
                            M=m,
                            method=name,
                            ap=average_precision(true, y[a, b]),
                            estimated=int(choice.sum()),
                            tp=int(tp),
                            fp=int(fp),
                            fn=int(fn),
                            f1=float(2 * tp / (2 * tp + fp + fn)),
                            probe_T=probe_t,
                            response_mae=float(abs(rec - ref)[a, b].mean()),
                        )
                    )
                    if seed == cfg["seeds"][0]:
                        store_npz(
                            out / f"{name}_{j}_{m}.npz",
                            dict(
                                recovered=choice,
                                probe=rec,
                                scores=y[a, b],
                                curve=curve if name == "prefix" else np.array([]),
                            ),
                        )
        table(out / "blind.csv", rows)
        print(seed, len(rows), len(cache), flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--config", default="research")
    pa.add_argument("--models", type=Path, default=Path("artifacts/models"))
    pa.add_argument("--out", type=Path, default=Path("artifacts/blind"))
    a = pa.parse_args()
    verify(config(a.config), a.models, a.out)

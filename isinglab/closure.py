"""Recover the hidden karate graph and probe new equilibrium responses."""

import argparse
from pathlib import Path

import numpy as np

from .graph import Graph, network
from .inverse import average_precision, upper
from .io import config, store_npz, table, write_json
from .physics import simulate


def top_k(score, k, seed):
    # Break ties without consulting the hidden graph or the order of nodes.
    tie = np.random.default_rng(seed).random(len(score))
    ind = np.lexsort((tie, -score))[:k]
    label = np.zeros(len(score), bool)
    label[ind] = True
    return label


def probe(g, T, rep=0):
    """Use common random numbers across graph reconstructions with canonical edge order."""
    graphs = Graph(g.n, np.asarray(sorted(map(tuple, g.edges)), np.int32).reshape(-1, 2))
    s = simulate(graphs, T, 32768, warm=2000, thin=2, seed=7_000_000 + rep).spins.astype(float)
    corr = (s.T @ s) / len(s)
    return corr


def compare(cfg, source, out):
    out.mkdir(exist_ok=True, parents=True)
    probe_temp = 3.5
    g = network("karate")
    a, b = upper(g.n)
    edges = np.stack([a, b], 1)
    y_true = g.adjacency()[a, b] > 0
    ref = probe(g, probe_temp)
    alt = probe(g, probe_temp, 1)
    cache = {y_true.tobytes(): ref}
    rows = []
    for seed in cfg["seeds"]:
        for idx, t in enumerate(cfg["inverse"]["temperatures"]):
            for m in cfg["inverse"]["sizes"]:
                file = source / f"karate_{seed}_{idx}_{m}.npz"
                with np.load(file) as z:
                    methods = {
                        "GNN_78": z["prob"][a, b],
                        "GNN_blind": z["prob"][a, b],
                        "L1_78": np.abs(z["l1"][a, b]),
                        "corr_78": np.abs(z["corr"][a, b]),
                    }
                for name, scores in methods.items():
                    blind = name.endswith("blind")
                    choice = (
                        (scores >= 0.5) if blind else top_k(scores, len(g.edges), seed * 100 + idx)
                    )
                    key = choice.tobytes()
                    if key not in cache:
                        cache[key] = probe(Graph(g.n, edges[choice]), probe_temp)
                    rec = cache[key]
                    tp = np.sum(choice & y_true)
                    fp = np.sum(choice & ~y_true)
                    fn = np.sum(~choice & y_true)
                    rows.append(
                        dict(
                            seed=seed,
                            T=t,
                            M=m,
                            method=name,
                            ap=average_precision(y_true, scores),
                            estimated=int(choice.sum()),
                            tp=int(tp),
                            fp=int(fp),
                            fn=int(fn),
                            f1=float(2 * tp / (2 * tp + fp + fn)),
                            probe_T=probe_temp,
                            response_mae=float(abs(rec - ref)[a, b].mean()),
                        )
                    )
                    if seed == cfg["seeds"][0]:
                        store_npz(
                            out / f"{name}_{idx}_{m}.npz",
                            dict(recovered=choice, probe=rec, scores=scores),
                        )
        table(out / "recovery.csv", rows)
        print(seed, "reconstructions", len(rows), "unique", len(cache), flush=True)
    store_npz(out / "truth.npz", dict(edges=g.edges, probe=ref, probe2=alt))
    write_json(
        out / "study.json",
        dict(
            probe_T=probe_temp,
            independent_mc_mae=float(abs(alt - ref)[a, b].mean()),
            unique_graphs=len(cache),
            runs=len(rows),
            samples=32768,
            seeds=cfg["seeds"],
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="research")
    ap.add_argument("--source", type=Path, default=Path("artifacts/inverse"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/closure"))
    args = ap.parse_args()
    compare(config(args.config), args.source, args.out)

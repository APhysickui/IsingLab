"""Same graph, same temperature: propagation, mixing and reconstruction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .graph import network
from .invdata import TEST_FAMILIES, correlation
from .inverse import average_precision, load_pair, pair_infer, upper
from .io import config, table, write_json
from .physics import ess, simulate


def run(cfg, models, out):
    torch.set_num_threads(1)
    temperatures = [
        0.8,
        1.2,
        1.5,
        1.8,
        2.0,
        2.2,
        2.4,
        2.6,
        2.8,
        3.0,
        3.25,
        3.5,
        3.75,
        4.0,
        4.5,
        5.0,
        6.0,
        7.0,
        8.0,
        10.0,
    ]
    rows = []
    for seed in cfg["seeds"]:
        pair = load_pair(models / f"pair_{seed}.pt")
        for family in TEST_FAMILIES:
            g = network(family, 36, 1_300_000 + seed)
            idx = upper(g.n)
            dist = np.stack([g.distances(i) for i in range(g.n)])[idx]
            far = dist >= max(3, int(np.ceil(dist.max() / 2)))
            edges = g.adjacency()[idx] > 0
            for j, t in enumerate(temperatures):
                base = 17_000_000 + seed * 10000 + TEST_FAMILIES.index(family) * 100 + j
                ref = simulate(g, t, 12288, 1200, method="wolff", seed=base)
                m = np.abs(ref.spins.mean(1))
                met = simulate(g, t, 8192, 1500, method="metropolis", seed=base + 100_000_000)
                a = np.abs(met.spins.mean(1))
                inv = simulate(
                    g, t, 1000, 1000, thin=8, method="wolff", seed=base + 200_000_000
                ).spins
                score, _ = pair_infer(pair, correlation(inv), len(inv))
                rows.append(
                    dict(
                        seed=seed,
                        family=family,
                        N=g.n,
                        T=t,
                        chi=g.n * m.var() / t,
                        far_mean=float(correlation(ref.spins)[idx][far].mean())
                        if far.any()
                        else None,
                        abs_m=m.mean(),
                        tau_met=len(a) / max(1.0, ess(a)),
                        tau_wolff=len(m) / max(1.0, ess(m)),
                        ess_met=ess(a),
                        ess_wolff=ess(m),
                        edge_ap=average_precision(edges, score[idx]),
                        corr_ap=average_precision(edges, abs(correlation(inv)[idx])),
                    )
                )
            table(out / "coupled.csv", rows)
        print(seed, len(rows), flush=True)
    write_json(
        out / "protocol.json",
        dict(
            temperatures=temperatures,
            seeds=cfg["seeds"],
            M=1000,
            description="Finite graphs. Susceptibility uses |m|. Times in native algorithm updates.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--out", type=Path, default=Path("artifacts/coupled"))
    p.add_argument("--config", default="research")
    args = p.parse_args()
    run(config(args.config), args.models, args.out)

"""Deliberately outside the training distribution: frustrated bonds on small systems."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .graph import Graph, lattice
from .inverse import average_precision, infer, load_pair, upper
from .io import config, table
from .models import load_model, predict
from .physics import bp, exact, simulate


def benchmark(cfg, models, out):
    torch.set_num_threads(1)
    rows = []
    base = lattice(4)
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed + 45133)
        gauge = rng.choice([-1, 1], base.n)
        pairs = base.edges
        gauge_j = gauge[pairs[:, 0]] * gauge[pairs[:, 1]]
        bonds = dict(
            uniform=np.ones(len(pairs)),
            random_J=rng.uniform(0.35, 1.65, len(pairs)),
            anti=-np.ones(len(pairs)),
            gauge=gauge_j,
            spin_glass=rng.choice([-1.0, 1.0], len(pairs)),
        )
        model = {
            name: load_model(models / f"base_{name}_{seed}.pt")
            for name in ("neuralbp", "plain", "recurrent")
        }
        inv = load_pair(models / f"pair_{seed}.pt")
        for case, J in bonds.items():
            g = Graph(16, base.edges, J)
            for temp in (1.4, 2.2691853142, 3.6):
                ref = exact(g, temp)
                X = np.eye(g.n)
                maps = {name: predict(net, g, temp, X) for name, net in model.items()}
                maps["BP"] = np.stack([bp(g, temp, row) for row in X])
                # i.i.d. exact draws isolate inversion from the mixing of a spin glass.
                s = ref["states"][rng.choice(len(ref["p"]), size=1000, p=ref["p"])]
                ranks = infer(s, inv)
                idx = upper(g.n)
                truth = g.adjacency()[idx] / temp
                h = simulate(
                    g, temp, 4096, warm=1000, method="checkerboard", seed=seed
                ).spins.astype(float)
                maps["checkerboard"] = h.T @ h / len(h)
                for name, hat in maps.items():
                    rows.append(
                        dict(
                            seed=seed,
                            kind=case,
                            T=temp,
                            task="forward",
                            method=name,
                            error=abs(hat - ref["corr"])[~np.eye(g.n, dtype=bool)].mean(),
                            ap=None,
                        )
                    )
                for name, (score, K) in ranks.items():
                    rows.append(
                        dict(
                            seed=seed,
                            kind=case,
                            T=temp,
                            task="inverse",
                            method=name,
                            error=np.sqrt(np.mean((K[idx] - truth) ** 2)),
                            ap=average_precision(truth != 0, score[idx]),
                        )
                    )
        table(out / "signed.csv", rows)
        print(seed, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research")
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--out", type=Path, default=Path("artifacts/signed"))
    args = p.parse_args()
    benchmark(config(args.config), args.models, args.out)

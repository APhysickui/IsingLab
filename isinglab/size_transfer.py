"""A held-out N experiment for the 36-node inverse model at fixed T=4."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .graph import network
from .invdata import FAMILIES
from .inverse import average_precision, infer, load_pair, upper
from .io import config, machine, table, write_json
from .physics import ess, simulate


def size_test(cfg, models, out):
    torch.set_num_threads(1)
    start = perf_counter()
    rows = []
    for seed in cfg["seeds"]:
        model = load_pair(models / f"pair_{seed}.pt")
        for n in cfg["N"]:
            for f, kind in enumerate(FAMILIES):
                key = 93_000_000 + seed * 10000 + 10 * n + f
                g = network(kind, n, key)
                T = cfg["T"]
                idx = upper(n)
                truth = g.adjacency()[idx] > 0
                # Keep approximately the same number of proposed clusters per site.
                thin = max(1, round(8 * n / 36))
                x = simulate(
                    g, T, max(cfg["M"]), warm=40 * n, thin=thin, seed=key + 200_000_000
                ).spins
                for m in cfg["M"]:
                    s = x[:m]
                    stat = ess(abs(s.mean(1)))
                    for name, (scores, K) in infer(s, model).items():
                        rows.append(
                            dict(
                                seed=seed,
                                kind=kind,
                                N=n,
                                T=T,
                                M=m,
                                thin=thin,
                                method=name,
                                ap=average_precision(truth, scores[idx]),
                                K_rmse=float(np.mean((K[idx] - truth / T) ** 2) ** 0.5),
                                ess_abs=stat,
                                density=float(truth.mean()),
                            )
                        )
            table(out / "size_transfer.csv", rows)
            print("size", seed, n, len(rows), round(perf_counter() - start, 1), flush=True)
    write_json(out / "meta.json", dict(cfg=cfg, machine=machine(), seconds=perf_counter() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="size_transfer")
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--out", type=Path, default=Path("artifacts/size_transfer"))
    args = p.parse_args()
    size_test(config(args.config), args.models, args.out)

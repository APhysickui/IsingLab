"""Independent chains for the finite-size thermodynamics experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .graph import lattice
from .io import config, machine, table, write_json
from .physics import TC2, ess, observables, series, simulate


def _point(job):
    L, t, seed, n = job
    g = lattice(L)
    start = perf_counter()
    # At high T a cluster may flip just a handful of sites. A predetermined
    # stride per (size, T) avoids adaptive, state-dependent measurement bias.
    stride = max(1, g.n // (8 if t >= 3 else 32 if t >= 2.6 else 128)) if t >= 2.4 else 1
    run = simulate(g, t, n, 500 + g.n, thin=stride, seed=seed)
    sec = perf_counter() - start
    e, m = series(g, run.spins)
    return dict(
        L=L,
        T=t,
        seed=seed,
        samples=n,
        thin=stride,
        seconds=sec,
        ess_e=ess(e),
        ess_abs=ess(np.abs(m)),
        cluster_mean=run.work / (n * stride + 500 + g.n),
        **observables(g, run.spins, t),
    )


def phase(cfg, folder="artifacts", workers=2):
    folder = Path(folder)
    c = cfg["phase"]
    jobs = [
        (side, t, seed + 10000 * i + 1000000 * side, c["samples"])
        for side in c["sizes"]
        for i, t in enumerate(c["temperatures"])
        for seed in cfg["seeds"]
    ]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(_point, jobs):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), "/", len(jobs), round(perf_counter() - start, 1), "s", flush=True)
                table(folder / "phase.csv", rows)
    table(folder / "phase.csv", rows)
    write_json(
        folder / "phase_meta.json",
        dict(
            settings=c,
            machine=machine(),
            seeds=cfg["seeds"],
            exact_Tc=TC2,
            seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    phase(config(args.config), args.out, args.workers)

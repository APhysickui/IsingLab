"""Independent 3D and 4D scans of clean periodic hypercubes."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import TC
from .graph import lattice
from .io import config, machine, table, write_json
from .physics import ess, series, simulate


def point(job):
    d, L, t, i, seed, samples = job
    g = lattice(L, d)
    key = 500_000_000 + d * 1_000_000 + L * 10000 + i * 100 + seed
    # Fixed before the chain starts. Fewer sites per cluster at high T.
    ratio = t / TC[d]
    thin = max(1, g.n // (192 if ratio > 1.04 else 1000 if ratio > 0.995 else 5000))
    now = time.perf_counter()
    s0 = simulate(g, t, 1, 120, method="checkerboard", seed=key + 20_000_000).spins[0]
    warm = 800 + g.n // 3
    sims = simulate(g, t, samples, warm, thin, seed=key, initial=s0)
    e, m = series(g, sims.spins)
    m2 = (m**2).mean()
    return dict(
        d=d,
        L=L,
        N=g.n,
        T=t,
        seed=seed,
        rng=key,
        samples=samples,
        warm=warm,
        thin=thin,
        seconds=time.perf_counter() - now,
        e=e.mean(),
        abs_m=np.abs(m).mean(),
        chi_abs=g.n * np.abs(m).var() / t,
        binder=1 - (m**4).mean() / (3 * m2 * m2),
        cv=g.n * e.var() / t**2,
        ess_energy=ess(e),
        ess_absm=ess(abs(m)),
        mean_cluster=sims.work / (warm + thin * samples),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="highdim")
    p.add_argument("--out", type=Path, default=Path("artifacts/highdim"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    cfg = config(args.config)
    jobs = [
        (a["d"], L, t, i, seed, cfg["samples"])
        for a in cfg["axes"]
        for L in a["L"]
        for i, t in enumerate(a["T"])
        for seed in cfg["seeds"]
    ]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for r in pool.map(point, jobs, chunksize=1):
            rows.append(r)
            if len(rows) % 10 == 0:
                print(
                    len(rows),
                    "/",
                    len(jobs),
                    r["d"],
                    r["L"],
                    r["T"],
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
                table(args.out / "curves.csv", rows)
    table(args.out / "curves.csv", rows)
    write_json(
        args.out / "metadata.json",
        dict(cfg=cfg, seconds=time.perf_counter() - start, machine=machine()),
    )


if __name__ == "__main__":
    main()

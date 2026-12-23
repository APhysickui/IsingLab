"""Held-out reference maps. Separate file per graph for restartability."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import TC
from .graph import lattice
from .io import config, machine, store_npz, write_json
from .physics import native, simulate


def name(L, d, drop, seed):
    return f"d{d}_L{L}_p{int(round(drop*100))}_s{seed}.npz"


def reference(job):
    L, d, drop, seed, temperatures, samples, folder = job
    path = Path(folder) / name(L, d, drop, seed)
    base = int(seed + 1_000_000 * d + L * 10000)
    T = np.asarray(temperatures, float) * TC[d]
    if path.exists():
        with np.load(path) as f:
            if "counts" in f and f["n_samples"] == samples and np.array_equal(f["T"], T):
                return path.name, float(f["diff"].max()), 0.0
            cached = dict(f) if f["n_samples"] == samples and np.array_equal(f["T"], T) else None
    else:
        cached = None
    t0 = time.perf_counter()
    g = lattice(L, d, drop=drop, seed=base)
    source = int(np.random.default_rng(base + 777).integers(g.n))
    dist = g.distances(source)
    start = np.ones(g.n, dtype=np.int8)
    both = []
    work = []
    elapsed = []
    counts = []
    first = []
    for i, temp in enumerate(T):
        if cached is not None and cached["diff"][i] <= 0.02:
            both.append(cached["pair"][i])
            work.append(cached["work"][i])
            elapsed.append(cached["seconds"][i])
            counts.append(samples)
            first.append(cached["diff"][i])
            continue
        pair = []
        work_pair = []
        timer = time.perf_counter()
        # Independent hot and cold preparations. Use local sweeps to avoid
        # O(N) single-site clusters far into the high-temperature phase.
        for j in range(4):
            if j == 2:
                first.append(float(np.abs(pair[0] - pair[1]).mean()))
                if first[-1] <= 0.02:
                    break
                pair.clear()
                work_pair.clear()
            if j < 2 and cached is not None:
                pair.append(cached["pair"][i, j])
                work_pair.append(cached["work"][i, j])
                continue
            rng = base * 2000 + int(100 * drop) * 20 + 2 * i + (j % 2) + (10**10 if j >= 2 else 0)
            init = start if j % 2 else None
            heated = simulate(
                g, temp, 1, warm=100, method="checkerboard", seed=rng + 200_000_000, initial=init
            )
            # A warm-up independent of subsequent measurements.
            high = temp > TC[d] * 1.16
            mode = "checkerboard" if high else "wolff"
            warm = 100 if high else 300 + min(3 * g.n, 2400)
            chain = simulate(
                g,
                temp,
                samples * (8 if j >= 2 else 1),
                warm=warm,
                method=mode,
                seed=rng,
                source=source,
                initial=heated.spins[0],
                store=False,
            )
            pair.append(chain.fk)
            work_pair.append(chain.work)
        both.append(pair)
        counts.append(samples * (8 if first[-1] > 0.02 else 1))
        work.append(work_pair)
        elapsed.append(time.perf_counter() - timer)
    both = np.asarray(both, dtype=np.float32)
    diff = np.abs(both[:, 0] - both[:, 1]).mean(1)
    store_npz(
        path,
        dict(
            L=L,
            dim=d,
            seed=seed,
            drop=drop,
            source=source,
            edges=g.edges,
            T=T,
            dist=dist,
            pair=both,
            diff=diff,
            work=work,
            n_samples=samples,
            seconds=elapsed,
            counts=counts,
            first_difference=first,
        ),
    )
    return path.name, float(diff.max()), time.perf_counter() - t0


def build(cfg, folder, workers=3):
    start = time.perf_counter()
    c = cfg["transfer"]
    jobs = [
        (L, d, p, s, c["reduced"], c["samples"], str(folder))
        for L, d in c["sizes"]
        for p in c["drop"]
        for s in cfg["seeds"]
    ]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(reference, jobs)):
            if (i + 1) % 5 == 0:
                print(
                    i + 1,
                    "/",
                    len(jobs),
                    result[0],
                    "max Δ",
                    round(result[1], 4),
                    "wall",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    write_json(
        folder / "manifest.json",
        dict(
            settings=c,
            seeds=cfg["seeds"],
            machine=machine(),
            elapsed=time.perf_counter() - start,
            backend="native" if native() else "python",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research")
    p.add_argument("--folder", default="artifacts/reference")
    p.add_argument("--workers", default=3, type=int)
    args = p.parse_args()
    build(config(args.config), args.folder, args.workers)

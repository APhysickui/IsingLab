"""Generate randomized, disjoint pin and masked-conditional tasks."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .graph import Graph, lattice
from .io import config, machine, signature, store_npz, write_json
from .physics import TC2, native, simulate

# Reference temperatures for reduced-temperature sampling, not fitted transition points.
TC = {2: TC2, 3: 4.512, 4: 6.68}


def _instance(params):
    L, d, seed, samples, masks = params
    rng = np.random.default_rng(seed)
    g = lattice(L, d)
    # Preserve shared edge indexing with zero-weight placeholders.
    drop = rng.choice([0.0, 0.0, 0.05, 0.1, 0.2, 0.3])
    J = (rng.random(len(g.edges)) >= drop).astype(float)
    if rng.random() < 0.25:
        J *= rng.uniform(0.65, 1.35, size=J.shape)
    g = Graph(g.n, g.edges, J)
    T = TC[d] * rng.uniform(0.43, 1.67) * (1 - 0.6 * drop)
    source = int(rng.integers(g.n))
    samples = max(samples, masks)
    run = simulate(g, T, samples, 120 + g.n, source=source, seed=seed + 1000)
    obs = np.zeros((masks + 1, g.n), dtype=np.int8)
    target = np.zeros_like(obs, dtype=np.float32)
    obs[0, source] = 1
    target[0] = run.fk
    # Teacher forcing from equilibrium snapshots. Mask selection is independent of spins.
    for k, state in enumerate(run.spins[rng.choice(samples, masks, replace=False)], 1):
        obs[k] = state
        target[k] = state
        if k % 2:
            b = rng.integers(1, min(g.n, 33))
            start = rng.integers(g.n)
            order = np.argsort(g.distances(start) + rng.random(g.n) * 0.9)
            hidden = order[:b]
            if k > 1:
                hidden = rng.permutation(hidden)[: rng.integers(1, b + 1)]
        else:
            hidden = rng.choice(g.n, size=int(rng.integers(1, g.n)), replace=False)
        obs[k, hidden] = 0
    return (J / T).astype(np.float32), obs, target


def generate(settings, folder="data", name="base", workers=2):
    folder = Path(folder)
    settings = dict(settings)
    start = time.perf_counter()
    meta = dict(
        settings=settings, machine=machine(), backend="native" if native() else "python", files={}
    )
    for split in ("train", "val"):
        count = settings["count"] if split == "train" else settings["val_count"]
        arrays = {}
        for L, d in settings["sizes"]:
            group = f"d{d}l{L}"
            base = (100_000_000 if split == "train" else 200_000_000) + d * 1_000_000 + L * 10000
            args = [(L, d, base + i, settings["samples"], settings["masks"]) for i in range(count)]
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    rows = list(pool.map(_instance, args, chunksize=12))
            else:
                rows = list(map(_instance, args))
            arrays[group + "_edges"] = lattice(L, d).edges
            for field, values in zip(("K", "obs", "target"), zip(*rows)):
                arrays[group + "_" + field] = np.stack(values)
            print(
                split,
                group,
                count,
                "graphs",
                round(time.perf_counter() - start, 1),
                "s",
                flush=True,
            )
        path = folder / f"{name}_{split}.npz"
        store_npz(path, arrays)
        meta["files"][path.name] = signature(path)
    meta["seconds"] = time.perf_counter() - start
    write_json(folder / f"{name}_data.json", meta)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--config", default="research")
    pa.add_argument("--name", default="base")
    pa.add_argument("--folder", default="data")
    pa.add_argument("--workers", type=int, default=2)
    pa.add_argument("--three", action="store_true")
    args = pa.parse_args()
    spec = config(args.config)["data"]
    if args.three:
        spec["sizes"] = [[4, 3], [6, 3]]
    generate(spec, args.folder, args.name, args.workers)

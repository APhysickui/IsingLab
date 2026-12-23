"""Graph-blind inputs for network reconstruction, disjoint seeds by phase."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .graph import Graph, network
from .io import config, machine, store_npz, write_json
from .physics import ess, simulate

FAMILIES = ("er", "ba", "sbm", "ws", "grid")
TEST_FAMILIES = FAMILIES + ("karate",)


def correlation(states):
    x = np.asarray(states, float)
    return x.T @ x / len(x)


def features(c, m):
    """Pair features use sample statistics alone. No labels, T, node IDs or graph."""
    n = len(c)
    eye = np.eye(n)
    C = c - eye
    C2 = C @ C
    power = np.diag(C2) / (n - 1)
    # Shrink before inversion. Missing data may require an eigenvalue floor.
    q = 0.04 + np.sqrt(n / m) * 0.35
    w, v = np.linalg.eigh(c)
    precision = (v / (np.maximum(w, 0) + q)) @ v.T
    inv = -precision
    partial = inv / np.sqrt(np.outer(precision.diagonal(), precision.diagonal()))
    pair_sum = power[:, None] + power
    common = C2 / (n - 2)
    D = np.abs(C)
    scale = np.full((n, n), np.log(m) / 8)
    channels = [
        C,
        D,
        common,
        np.abs(common),
        C - common,
        partial,
        inv,
        np.abs(inv),
        pair_sum / 2,
        np.abs(power[:, None] - power),
        scale,
        D * np.sqrt(m / n),
    ]
    x = np.stack(channels, axis=-1)
    x[np.arange(n), np.arange(n)] = 0.0
    return np.clip(x, -6, 6).astype(np.float32)


def snapshots(g, T, m, seed):
    # Constant stride within each chain. Samples remain time-correlated.
    return simulate(g, T, m, warm=800, thin=8, method="wolff", seed=seed).spins


def train_sample(job):
    seed, n, i = job
    rng = np.random.default_rng(seed)
    kind = FAMILIES[i % len(FAMILIES)]
    g = network(kind, n, seed)
    if rng.random() < 0.25:
        g = Graph(g.n, g.edges, rng.uniform(0.7, 1.3, len(g.edges)))
    T = np.exp(rng.uniform(np.log(0.75), np.log(11)))
    m = int(rng.choice([50, 100, 200, 500, 1000, 2000, 5000]))
    s = snapshots(g, T, m, seed + 40000)
    # A gauge flip preserves |J| and lets the model see both signs.
    gauge = np.ones(n) if rng.random() > 0.25 else rng.choice([-1, 1], n)
    perm = rng.permutation(n)
    x = features(correlation((s * gauge)[:, perm]), m)
    y = (g.adjacency() * np.outer(gauge, gauge) / T)[perm][:, perm]
    return x, y.astype(np.float32)


def test_sample(job):
    kind, seed, n, tidx, t, m, folder = job
    out = Path(folder) / f"{kind}_{seed}_{tidx}.npz"
    graph_seed = 800_000 + seed
    rng_seed = 8_000_000 + seed * 1000 + tidx * 10 + TEST_FAMILIES.index(kind)
    g = network(kind, n, graph_seed)
    s = snapshots(g, t, m, rng_seed)
    s = s * np.random.default_rng(rng_seed + 333).choice([-1, 1], (m, 1)).astype(np.int8)
    store_npz(
        out,
        dict(
            spins=s,
            T=t,
            seed=seed,
            kind=kind,
            edges=g.edges,
            ess_abs=ess(abs(s.mean(1))),
            graph_seed=graph_seed,
        ),
    )
    return len(s)


def generate(cfg, folder="data", test_folder="artifacts/inverse_data", workers=2):
    cfg0 = cfg["inverse"]
    tic = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, split in enumerate(("train", "val")):
            count = cfg0["train" if split == "train" else "validate"]
            jobs = [(int(2_000_000 + k * 1_000_000 + i), cfg0["n"], i) for i in range(count)]
            xs, ys = zip(*pool.map(train_sample, jobs, chunksize=5))
            store_npz(Path(folder) / f"inverse_{split}.npz", dict(X=np.stack(xs), Y=np.stack(ys)))
            print(split, count, "wall", round(time.perf_counter() - tic, 2), flush=True)
        tests = [
            (kind, s, cfg0["n"], i, t, max(cfg0["sizes"]), test_folder)
            for kind in TEST_FAMILIES
            for s in cfg["seeds"]
            for i, t in enumerate(cfg0["temperatures"])
        ]
        count = sum(pool.map(test_sample, tests, chunksize=2))
    write_json(
        Path(folder) / "inverse_data.json",
        dict(
            seeds=cfg["seeds"],
            settings=cfg0,
            machine=machine(),
            seconds=time.perf_counter() - tic,
            tests=len(tests),
            test_observations=count,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research")
    p.add_argument("--folder", default="data")
    p.add_argument("--test-folder", default="artifacts/inverse_data")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    generate(config(a.config), a.folder, a.test_folder, a.workers)

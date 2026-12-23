"""Time a *new* single-source response map. No reused equilibrium states."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from .graph import Graph
from .io import config, machine, table, write_json
from .physics import bp, native, simulate
from .reference import name
from .scaling import load_scale, predict_scale


def fast_distances(g, source):
    p, v, w = g.csr
    result = shortest_path(
        csr_matrix((w, v, p), shape=(g.n, g.n)),
        directed=True,
        unweighted=True,
        indices=source,
        method="D",
    )
    return np.where(np.isfinite(result), result, -1).astype(np.int32)


def study(cfg, models, folder, out):
    if not native():
        raise RuntimeError("Build native solver first")
    torch.set_num_threads(1)
    rows = []
    c = cfg["transfer"]
    loops = 7
    tic = time.perf_counter()
    for seed in cfg["seeds"]:
        net = load_scale(models / f"scale_{seed}.pt")
        for L, d in c["sizes"]:
            if d != 2 or L <= 12:
                continue
            for dp, drop in enumerate(c["drop"]):
                with np.load(folder / name(L, d, drop, seed)) as z:
                    g = Graph(L * L, z["edges"])
                    truth = z["pair"].mean(1)
                    temp = z["T"]
                    source = int(z["source"])
                    assert np.array_equal(fast_distances(g, source), z["dist"])
                mask = np.arange(g.n) != source
                obs = np.zeros(g.n)
                obs[source] = 1
                for i, t in enumerate(temp):

                    def record(method, samples, seconds, y):
                        rows.append(
                            dict(
                                L=L,
                                T=t,
                                drop=drop,
                                seed=seed,
                                method=method,
                                samples=samples,
                                ms=seconds * 1000,
                                mae=float(np.mean(abs(y - truth[i])[mask])),
                            )
                        )

                    # Cost includes computing the graph distance at query time.
                    durations = []
                    for _ in range(loops):
                        start = time.perf_counter()
                        dist = fast_distances(g, source)
                        pred = predict_scale(net, g.edges, t, dist, source)[0]
                        durations.append(time.perf_counter() - start)
                    record("scale", 0, float(np.median(durations)), pred)
                    start = time.perf_counter()
                    hat = bp(g, t, obs, steps=12, damping=0)
                    record("BP12", 0, time.perf_counter() - start, hat)
                    for k, n in enumerate((32, 128, 512, 2048, 8192)):
                        key = 900_000_000 + seed * 1_000_000 + L * 1000 + dp * 100 + i * 10 + k
                        start = time.perf_counter()
                        # A short, fixed preparation. No truth-dependent stopping.
                        initial = simulate(g, t, 1, 48, method="checkerboard", seed=key).spins[0]
                        y = simulate(
                            g,
                            t,
                            n,
                            300,
                            method="wolff",
                            seed=key + 1_000_000_000,
                            initial=initial,
                            source=source,
                            store=False,
                        ).fk
                        record("FK", n, time.perf_counter() - start, y)
            table(out / "latency.csv", rows)
            print(seed, L, len(rows), round(time.perf_counter() - tic, 1), flush=True)
    write_json(
        out / "latency.json",
        dict(
            machine=machine(),
            scaling_repeats=loops,
            elapsed=time.perf_counter() - tic,
            setup="Host CPU, one thread. Excludes shared graph preparation and reading model weights. Scale includes shortest paths. New MC chain per query.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--ref", type=Path, default=Path("artifacts/confirm_ref"))
    p.add_argument("--out", type=Path, default=Path("artifacts/latency"))
    p.add_argument("--config", default="confirm")
    a = p.parse_args()
    study(config(a.config), a.models, a.ref, a.out)

"""Single-process wall-clock comparison, including warmup and Python call overhead."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .graph import lattice
from .io import config, machine, table, write_json
from .models import load_model
from .physics import ess, exact, series, simulate
from .proposals import fast_mh


def split_rhat(x):
    b, n = x.shape
    h = n // 2
    if h < 2:
        raise ValueError("need >=4 observations per chain")
    sx = np.concatenate((x[:, :h], x[:, -h:]))
    w = np.mean(np.var(sx, axis=1, ddof=1))
    return np.sqrt((h - 1) / h + np.var(sx.mean(axis=1), ddof=1) / w) if w > 0 else np.inf


def summarize(g, s, seconds):
    e, m = series(g, s.reshape(-1, g.n))
    out = {}
    for tag, x in (("e", e), ("absm", abs(m)), ("m", m)):
        a = x.reshape(s.shape[:2])
        n = sum(map(ess, a))
        out[tag] = float(x.mean())
        out["ess_" + tag] = n
        out["ess_s_" + tag] = n / seconds
        out["tau_" + tag] = a.size / n if n else np.inf
        out["rhat_" + tag] = split_rhat(a)
        out["se_" + tag] = np.std(a.mean(1), ddof=1) / len(a) ** 0.5
    return out


def ref(g, T):
    if g.n <= 16:
        ex = exact(g, T)
        return ex["e"], ex["abs_m"]
    refdata = simulate(g, T, 65536, 2000, seed=90331)
    e, m = series(g, refdata.spins)
    return float(e.mean()), float(np.mean(abs(m)))


def benchmark(cfg, models, out):
    torch.set_num_threads(1)
    c = cfg["benchmark"]
    b = c["chains"]
    n = c["samples"]
    warm = c["warm"]
    rows = []
    start = time.perf_counter()
    for L in c["sizes"]:
        g = lattice(L)
        methods = [("wolff", 0), ("metropolis", 0), ("checkerboard", 0), ("heatbath", 0)]
        methods.extend(
            (method, k) for k in c["blocks"] if k <= g.n for method in ("parallel_MH", "ar_MH")
        )
        for ti, temp in enumerate(c["temperatures"]):
            e_ref, absm_ref = ref(g, temp)
            for seed in cfg["seeds"]:
                model = load_model(models / f"base_neuralbp_{seed}.pt")
                # Eliminate lazy page-load cost for both classical and neural kernels.
                for method, _ in methods[:4]:
                    simulate(g, temp, 4, 4, method=method, seed=123)
                fast_mh(model, g, temp, 123, 4, 4, 4)
                order = np.random.default_rng(seed + ti * 100).permutation(len(methods))
                for index in order:
                    method, block = methods[index]
                    samples = []
                    tried, accepted = 0, 0
                    tic = time.perf_counter()
                    for chain in range(b):
                        rngseed = (
                            c.get("seed_offset", 0)
                            + 1_000_000 * seed
                            + L * 10000
                            + ti * 1000
                            + chain
                        )
                        if block:
                            s, info = fast_mh(
                                model, g, temp, rngseed, n, warm, block, method == "ar_MH"
                            )
                            tried += info[0]
                            accepted += info[1]
                        else:
                            s = simulate(g, temp, n, warm, method=method, seed=rngseed).spins
                        samples.append(s)
                    elapsed = time.perf_counter() - tic
                    stats = summarize(g, np.stack(samples), elapsed)
                    rows.append(
                        dict(
                            seed=seed,
                            L=L,
                            T=temp,
                            method=method,
                            block=block,
                            seconds=elapsed,
                            accept=accepted / tried if tried else None,
                            e_ref=e_ref,
                            absm_ref=absm_ref,
                            e_err=stats["e"] - e_ref,
                            absm_err=stats["absm"] - absm_ref,
                            **stats,
                        )
                    )
                    if block == 32 and method == "ar_MH":
                        print(
                            "largest block", seed, L, round(temp, 2), round(elapsed, 2), flush=True
                        )
                table(out / "benchmark.csv", rows)
                print(
                    seed,
                    L,
                    round(temp, 2),
                    len(rows),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    write_json(
        out / "benchmark_meta.json",
        dict(
            machine=machine(),
            seeds=cfg["seeds"],
            settings=c,
            seconds=time.perf_counter() - start,
            local_probability=0.10,
            timing="one native CPU thread. Clock includes chain setup, local mixture and burn-in. Excludes training, model load, diagnostics.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research")
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--out", type=Path, default=Path("artifacts/benchmark"))
    args = p.parse_args()
    benchmark(config(args.config), args.models, args.out)

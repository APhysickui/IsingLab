"""Command line for the most useful experiments. Run from the project root."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import TC2, bp, exact, lattice, network, observables, response, simulate
from .io import ROOT, config, store_npz
from .physics import ALGORITHMS


def emit(d):
    print(
        json.dumps(
            d,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x),
        )
    )


def build_parser():
    p = argparse.ArgumentParser(prog="isinglab", description="Graph Ising laboratory, k_B = 1")
    sub = p.add_subparsers(dest="cmd", required=True)
    graph = argparse.ArgumentParser(add_help=False)
    graph.add_argument(
        "--kind", default="lattice", choices=["lattice", "er", "ws", "ba", "sbm", "karate"]
    )
    graph.add_argument("--L", type=int, default=4, help="lattice side or number of graph nodes")
    graph.add_argument("--dim", type=int, default=2)
    graph.add_argument("--drop", type=float, default=0.0)
    graph.add_argument("--T", type=float, default=TC2)
    graph.add_argument("--seed", type=int, default=11)
    graph.add_argument("--out", type=Path, help="write an additional .npz")
    sim = sub.add_parser("simulate", parents=[graph], help="equilibrium observables")
    sim.add_argument("--method", choices=[*ALGORITHMS, "exact"], default="wolff")
    sim.add_argument("--samples", type=int, default=4096)
    sim.add_argument("--warm", type=int, default=1000)
    sim.add_argument("--thin", type=int, default=1)
    ref = sub.add_parser("predict", parents=[graph], help="response to one pinned spin")
    ref.add_argument(
        "--model",
        choices=["scale", "neuralbp", "recurrent", "plain", "BP", "FK", "exact"],
        default="scale",
    )
    ref.add_argument("--source", type=int, default=0)
    ref.add_argument("--weights", type=Path)
    ref.add_argument("--steps", type=int)
    prop = sub.add_parser("sample", parents=[graph], help="MH-corrected neural proposal")
    prop.add_argument("--samples", type=int, default=1024)
    prop.add_argument("--warm", type=int, default=512)
    prop.add_argument("--block", type=int, default=4)
    prop.add_argument("--autoregressive", action="store_true")
    inv = sub.add_parser("infer", help="rank edges from an array of +/-1 spins")
    inv.add_argument(
        "input", type=Path, help="npz with 'spins', .npy, or numeric CSV (rows=snapshots)"
    )
    inv.add_argument(
        "--T", type=float, help="known T with J=1 enables validation-based graph selection"
    )
    inv.add_argument("--out", type=Path)
    inv.add_argument("--limit", type=int, default=10)
    bench = sub.add_parser("benchmark", help="wall clock and effective sample comparison")
    bench.add_argument("--config", default="smoke")
    bench.add_argument("--out", type=Path, default=Path("artifacts/tmp/benchmark"))
    sub.add_parser("studio", help="print path to offline studio")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    model_dir = ROOT / "artifacts/models"
    if a.cmd == "studio":
        print((ROOT / "IsingLab.html").as_uri())
        return
    if a.cmd == "benchmark":
        from .samplebench import benchmark

        benchmark(config(a.config), model_dir, a.out)
        return
    if a.cmd == "infer":
        from .blind import rank_and_select
        from .inverse import infer, load_pair, upper

        if a.input.suffix == ".npz":
            with np.load(a.input) as f:
                states = f["spins"]
        elif a.input.suffix == ".npy":
            states = np.load(a.input, allow_pickle=False)
        else:
            states = np.loadtxt(a.input, delimiter=",", ndmin=2)
        if states.ndim != 2 or min(states.shape) < 3 or not np.isin(states, [-1, 1]).all():
            raise ValueError("expected M x N array of +/-1, both dimensions >=3")
        if a.limit < 1:
            raise ValueError("limit must be positive")
        model = load_pair(model_dir / "pair_11.pt")
        methods = infer(states, model)
        p = methods["GNN"][0]
        ab = upper(p.shape[0])
        keep = p[ab] >= 0.5
        selected_by = "p >= .5"
        if a.T is not None:
            if a.T <= 0 or len(states) < 20:
                raise ValueError("positive T and at least 20 snapshots for prefix selection")
            keep, p, curve = rank_and_select(model, states, a.T, 11)
            selected_by = "held-out pseudo-likelihood, unit J"
        edges = np.column_stack(ab)
        top = np.argsort(-p[ab])[: a.limit]
        emit(
            dict(
                selected_by=selected_by,
                estimated_edges=int(keep.sum()),
                top_edges=[(edges[j].tolist(), float(p[ab][j])) for j in top],
            )
        )
        if a.out:
            store_npz(
                a.out, dict(edges=edges[keep], score=p, **{k: v[1] for k, v in methods.items()})
            )
        return
    g = (
        lattice(a.L, a.dim, drop=a.drop, seed=a.seed)
        if a.kind == "lattice"
        else network(a.kind, a.L, a.seed).cut(a.drop, a.seed)
    )
    payload = {"edges": g.edges, "J": g.J, "h": g.h, "T": a.T, "seed": a.seed}
    if a.cmd == "predict":
        obs = np.zeros(g.n)
        if not 0 <= a.source < g.n or a.T <= 0:
            raise ValueError("invalid T or source")
        obs[a.source] = 1
        if a.model in ("FK", "exact"):
            y = response(g, a.T, a.source, seed=a.seed, method=a.model.lower())
        elif a.model == "BP":
            y = bp(g, a.T, obs, steps=a.steps or 64)
        elif a.model == "scale":
            if a.dim != 2 or a.kind != "lattice" or a.L < 3:
                raise ValueError("ScaleNet is a 2D square lattice model (L>=3)")
            from .scaling import load_scale, predict_scale

            f = load_scale(a.weights or model_dir / "scale_11.pt")
            y = predict_scale(f, g.edges, a.T, g.distances(a.source), a.source)[0]
        else:
            from .models import load_model, predict

            f = load_model(a.weights or model_dir / f"base_{a.model}_11.pt")
            y = predict(f, g, a.T, obs, a.steps)
        payload.update(response=y, source=a.source)
        emit(
            dict(
                model=a.model,
                source=a.source,
                mean=float(y.mean()),
                response=y[: min(64, g.n)],
                shown=min(64, g.n),
                n=g.n,
            )
        )
    elif a.cmd == "sample":
        from .models import load_model
        from .proposals import sample

        s, stats = sample(
            load_model(model_dir / "base_neuralbp_11.pt"),
            g,
            a.T,
            a.seed,
            a.samples,
            a.warm,
            a.block,
            a.autoregressive,
        )
        payload.update(spins=s)
        emit(
            dict(
                acceptance=float(stats[1] / stats[0]) if stats[0] else None,
                **observables(g, s, a.T),
            )
        )
    elif a.method == "exact":
        result = exact(g, a.T)
        payload.update(result)
        emit({k: v for k, v in result.items() if np.ndim(v) == 0})
    else:
        chain = simulate(g, a.T, a.samples, a.warm, a.thin, a.method, a.seed)
        payload.update(spins=chain.spins)
        emit(dict(method=a.method, backend=chain.backend, **observables(g, chain.spins, a.T)))
    if a.out:
        store_npz(a.out, payload)


if __name__ == "__main__":
    main()

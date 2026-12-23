"""Use the exact zero-field cut-edge law to compose a local solver on a tree of blocks."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from .graph import Graph, lattice
from .io import config, machine, store_npz, table, write_json
from .models import load_model, predict
from .physics import check_temperature, exact, simulate
from .scaling import load_scale


def twin(L, J):
    g = lattice(L)
    e = np.vstack((g.edges, g.edges + g.n, [0, g.n]))
    return Graph(2 * g.n, e, np.r_[np.ones(len(e) - 1), J])


def compose(g, T, source, solver):
    """Automatically remove cut edges. solver(block,T,entry) returns a pinned response.

    At zero field, marginalizing any single attachment leaves the rest of
    the graph unchanged. The transfer multiplier across a bridge is tanh(J/T).
    """
    check_temperature(T)
    if np.any(g.h != 0) or not 0 <= source < g.n:
        raise ValueError("a valid source and zero field are required")
    net = nx.Graph()
    net.add_nodes_from(range(g.n))
    net.add_weighted_edges_from(
        (int(u), int(v), float(w)) for (u, v), w in zip(g.edges, g.J) if w != 0
    )
    bridges = list(nx.bridges(net))
    links = [(i, j, net[i][j]["weight"]) for i, j in bridges]
    net.remove_edges_from(bridges)
    groups = [sorted(s) for s in nx.connected_components(net)]
    component = {vertex: k for k, group in enumerate(groups) for vertex in group}
    outgoing = [[] for _ in groups]
    for a, b, w in links:
        outgoing[component[a]].append((a, b, w))
        outgoing[component[b]].append((b, a, w))
    y = np.zeros(g.n)
    todo = [(source, 1.0, -1)]
    while todo:
        entry, alpha, parent = todo.pop()
        ident = component[entry]
        group = groups[ident]
        local = {j: i for i, j in enumerate(group)}
        raw = list(net.subgraph(group).edges(data="weight"))
        h = Graph(len(group), [(local[i], local[j]) for i, j, _ in raw], [w for _, _, w in raw])
        u = np.asarray(solver(h, T, local[entry]), float)
        if u.shape != (h.n,) or not np.isfinite(u).all() or abs(u[local[entry]] - 1) > 1.0e-6:
            raise ValueError("invalid local response")
        y[group] = alpha * u
        for i, j, w in outgoing[ident]:
            if component[j] != parent:
                todo.append((j, y[i] * np.tanh(w / T), ident))
    return y


def exact_block(g, T, source):
    return exact(g, T, {source: 1})["mean"]


@torch.inference_mode()
def direct(model, g, T, src):
    # The direct baseline deliberately applies the square-trained model outside
    # its original geometric domain, with the actual weighted edge list.
    e = torch.tensor(g.edges.T.copy(), dtype=torch.long)
    k = torch.tensor(g.J[None, :] / T, dtype=torch.float32)
    d = torch.tensor(g.distances(src)[None, :], dtype=torch.float32)
    return model(e, k, d, torch.tensor([src]))[0].cpu().numpy()


def _job(job):
    L, T, J, seed, n, models, folder, key = job
    torch.set_num_threads(1)
    g = twin(L, J)
    pin = L // 2 * (L + 1)
    model = load_scale(models / f"scale_{seed}.pt")
    nbp = load_model(models / f"base_neuralbp_{seed}.pt")
    obs = np.zeros(g.n)
    obs[pin] = 1
    hat = compose(g, T, pin, lambda h, t, s: direct(model, h, t, s))
    predictions = {
        "composed": hat,
        "direct_scale": direct(model, g, T, pin),
        "neuralbp": predict(nbp, g, T, obs, steps=4 * L + 6),
    }
    # Independent reference on the whole graph. Knowledge of the cut edge
    # is used for splitting evaluation metrics only, never to train the network.
    pairs = []
    for j in range(2):
        run = simulate(
            g,
            T,
            n,
            1000 + g.n,
            source=pin,
            store=False,
            seed=key + j * 10000000,
            initial=np.ones(g.n) if j else None,
        )
        pairs.append(run.fk)
    truth = np.mean(pairs, axis=0)
    subset = np.arange(g.n) >= L**2
    rows = []
    for label, y in predictions.items():
        err = np.abs(y - truth)
        rows.append(
            dict(
                method=label,
                L=L,
                seed=seed,
                T=T,
                J=J,
                source=pin,
                mae=err[np.arange(g.n) != pin].mean(),
                remote_mae=err[subset].mean(),
                home_mae=err[~subset].mean(),
                true_remote=truth[subset].mean(),
                predicted_remote=y[subset].mean(),
                disagreement=np.mean(abs(pairs[0] - pairs[1])),
            )
        )
    if seed == 11:
        store_npz(
            folder / f"pair_{L}_{T:.3f}_{J}.npz", dict(truth=truth, T=T, J=J, L=L, **predictions)
        )
    return rows


def study(cfg, models, out, workers):
    jobs = []
    for L in cfg["sizes"]:
        for t in cfg["temperatures"]:
            for j in cfg["couplings"]:
                for seed in cfg["seeds"]:
                    jobs.append(
                        (L, t, j, seed, cfg["samples"], models, out, 1_450_000_000 + len(jobs))
                    )
    start = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(_job, jobs), 1):
            rows.extend(batch)
            if i % 10 == 0:
                print(i, len(jobs), round(time.perf_counter() - start, 2), flush=True)
                table(out / "bridges.csv", rows)
    table(out / "bridges.csv", rows)
    write_json(
        out / "metadata.json",
        dict(machine=machine(), settings=cfg, elapsed=time.perf_counter() - start),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="bridge")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--models", type=Path, default=Path("artifacts/models"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/bridge"))
    args = ap.parse_args()
    study(config(args.config), args.models, args.out, args.workers)

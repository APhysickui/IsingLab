"""Load exported CSVs from IsingLab.html and independently recompute the model."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graph import Graph
from .io import ROOT, store_npz
from .physics import bp, check_temperature


@dataclass
class Capture:
    graph: Graph
    side: int
    dim: int
    temperature: float
    source: int
    draws: int
    seed: int
    solver: str
    spins: np.ndarray
    response: np.ndarray
    prediction: np.ndarray


def read_capture(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("empty capture")

    def scalar(field, convert=int):
        values = {convert(row[field]) for row in rows}
        if len(values) != 1:
            raise ValueError(f"inconsistent {field}")
        return values.pop()

    L = scalar("L")
    d = scalar("dim")
    T = scalar("T", float)
    src = scalar("source")
    solver = scalar("solver", str)
    draws = scalar("measurements")
    seed = scalar("graph_seed")
    check_temperature(T)
    if d not in (2, 3, 4) or L < 3 or L**d != len(rows) or not 0 <= src < len(rows) or draws <= 0:
        raise ValueError("invalid lattice parameters")
    if solver not in ("scale", "neural", "bp") or (solver == "scale" and d != 2):
        raise ValueError("invalid solver")
    rows.sort(key=lambda row: int(row["node"]))

    def col(key, typ=int):
        return np.array([typ(r[key]) for r in rows])

    n = len(rows)
    ids = np.arange(n)
    if not np.array_equal(col("node"), ids):
        raise ValueError("invalid node IDs")
    edges = []
    for axis in range(d):
        flag = col(f"axis_{axis}")
        if not np.isin(flag, [0, 1]).all():
            raise ValueError("invalid bond mask")
        stride = L ** (d - 1 - axis)
        dest = ids + np.where(ids // stride % L == L - 1, -(L - 1) * stride, stride)
        edges.append(np.stack((ids[flag == 1], dest[flag == 1]), 1))
    g = Graph(n, np.vstack(edges))
    s = col("spin")
    hits = col("fk_hits")
    pred = col("predicted", float)
    if not np.isin(s, [-1, 1]).all() or s[src] != 1:
        raise ValueError("invalid spin capture")
    if hits[src] != draws or np.any(hits < 0) or np.any(hits > draws):
        raise ValueError("invalid cluster counts")
    if pred[src] != 1 or not np.isfinite(pred).all() or np.any(abs(pred) > 1):
        raise ValueError("invalid prediction")
    return Capture(g, L, d, T, src, draws, seed, solver, s, hits / draws, pred)


def replay(c, models=ROOT / "artifacts/models"):
    g = c.graph
    obs = np.zeros(g.n)
    obs[c.source] = 1
    if c.solver == "scale":
        from .scaling import load_scale, predict_scale

        if len(g.edges) == 0:
            return obs
        model = load_scale(models / "scale_11.pt")
        return predict_scale(model, g.edges, c.temperature, g.distances(c.source), c.source)[0]
    if c.solver == "neural":
        from .models import load_model, predict

        return predict(load_model(models / "base_neuralbp_11.pt"), g, c.temperature, obs)
    return bp(g, c.temperature, obs, steps=64, damping=0.0, tol=0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    c = read_capture(args.file)
    y = replay(c)
    mask = np.arange(c.graph.n) != c.source
    result = dict(
        n=c.graph.n,
        edges=len(c.graph.edges),
        model=c.solver,
        source=c.source,
        temperature=c.temperature,
        draws=c.draws,
        max_browser_difference=float(np.max(abs(y - c.prediction))),
        error_against_capture=float(np.mean(abs(y - c.response)[mask])),
    )
    print(json.dumps(result, indent=2))
    if args.out:
        store_npz(
            args.out,
            dict(
                edges=c.graph.edges,
                spins=c.spins,
                captured=c.response,
                prediction=y,
                T=c.temperature,
                source=c.source,
                draws=c.draws,
            ),
        )


if __name__ == "__main__":
    main()

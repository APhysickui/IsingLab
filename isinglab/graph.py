"""Canonical, immutable graphs, edge couplings and site fields."""

from dataclasses import dataclass
from functools import cached_property

import networkx as nx
import numpy as np


@dataclass(frozen=True, eq=False)
class Graph:
    n: int
    edges: np.ndarray
    J: object = 1.0
    h: object = 0.0

    def __post_init__(self):
        if not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError("n must be a positive integer")
        original = np.asarray(self.edges)
        if original.size and (
            original.ndim != 2 or original.shape[1] != 2 or original.dtype.kind not in "iu"
        ):
            raise ValueError("expected integer pairs")
        if original.size and (original.min() < 0 or original.max() >= self.n):
            raise ValueError("invalid vertex")
        e = np.sort(original.astype(np.int32).reshape(-1, 2), axis=1)
        if np.any(e[:, 0] == e[:, 1]) or len(np.unique(e, axis=0)) != len(e):
            raise ValueError("use a simple graph without loops or multiple edges")
        for key, a in (
            ("edges", e),
            ("J", np.broadcast_to(self.J, (len(e),)).astype(float)),
            ("h", np.broadcast_to(self.h, (self.n,)).astype(float)),
        ):
            if not np.all(np.isfinite(a)):
                raise ValueError("non-finite parameter")
            a.setflags(write=False)
            object.__setattr__(self, key, a)

    @cached_property
    def csr(self):
        e = self.edges
        x, y = np.concatenate((e, e[:, ::-1])).T
        perm = np.argsort(x, kind="stable")
        p = np.concatenate(([0], np.cumsum(np.bincount(x, minlength=self.n)))).astype(np.int32)
        return p, np.ascontiguousarray(y[perm]), np.tile(self.J, 2)[perm]

    def adjacency(self):
        a = np.zeros((self.n, self.n))
        x, y = self.edges.T
        a[x, y] = a[y, x] = self.J
        return a

    def energy(self, s):
        s = np.asarray(s)
        if s.shape[-1] != self.n:
            raise ValueError("spin shape")
        a, b = self.edges.T
        return -(s[..., a] * s[..., b]) @ self.J - s @ self.h

    def field(self, s, i):
        p, y, w = self.csr
        sl = slice(p[i], p[i + 1])
        return self.h[i] + np.asarray(s)[..., y[sl]] @ w[sl]

    def distances(self, source):
        if not 0 <= source < self.n:
            raise ValueError("source")
        p, y, _ = self.csr
        queue = [source]
        d = np.full(self.n, -1, np.int32)
        d[source] = 0
        for i in queue:
            for j in y[p[i] : p[i + 1]]:
                if d[j] < 0:
                    queue.append(j)
                    d[j] = d[i] + 1
        return d

    def cut(self, drop, seed=0):
        if not 0 <= drop <= 1:
            raise ValueError("drop outside [0,1]")
        keep = np.random.default_rng(seed).random(len(self.edges)) >= drop
        return Graph(self.n, self.edges[keep], self.J[keep], self.h)


def lattice(L, dim=2, periodic=True, drop=0, seed=0, J=1.0, h=0.0):
    """L^dim hypercube. L=2 uses one simple edge per pair, no doubled bonds."""
    if L < 2 or not 1 <= dim <= 4:
        raise ValueError("L>=2, 1<=dim<=4")
    grid = np.arange(L**dim, dtype=np.int32).reshape((L,) * dim)
    e = []
    for d in range(dim):
        a = np.moveaxis(grid, d, 0)
        b = np.roll(a, -1, axis=0)
        if not periodic or L == 2:
            a, b = a[:-1], b[:-1]
        e.append(np.column_stack((a.ravel(), b.ravel())))
    g = Graph(grid.size, np.vstack(e), J, h)
    return g.cut(drop, seed) if drop else g


def network(kind, n=32, seed=0):
    if n < 8 and kind != "karate":
        raise ValueError("use n>=8")
    seed = int(seed)
    if kind == "er":
        g = nx.gnp_random_graph(n, 4 / (n - 1), seed=seed)
    elif kind == "ws":
        g = nx.watts_strogatz_graph(n, 4, 0.2, seed=seed)
    elif kind == "ba":
        g = nx.barabasi_albert_graph(n, 2, seed=seed)
    elif kind == "sbm":
        g = nx.stochastic_block_model(
            [n // 2, n - n // 2], [[min(0.95, 7 / n), 1 / n], [1 / n, min(0.95, 7 / n)]], seed=seed
        )
    elif kind == "karate":
        g = nx.karate_club_graph()
    elif kind == "grid":
        side = round(n**0.5)
        if side * side != n:
            raise ValueError("grid size must be square")
        return lattice(side, drop=0.18, seed=seed)
    else:
        raise ValueError(kind)
    return Graph(len(g), list(g.edges))

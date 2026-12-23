"""Exact and stochastic solvers, including a clean NumPy/Python reference."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

TC2 = 2 / np.log1p(np.sqrt(2.0))
ALGORITHMS = ("metropolis", "heatbath", "wolff", "checkerboard")


def check_temperature(T):
    if not (np.isfinite(T) and T > 0):
        raise ValueError("temperature must be positive and finite")


def _ferro(g):
    if np.any(g.J < 0) or np.any(g.h != 0):
        raise ValueError("Wolff and FK require zero field and ferromagnetic edges")


def exact(g, T, pins=None):
    """Enumerate <=16 spins in float64, stable even at low T."""
    check_temperature(T)
    if g.n > 16:
        raise ValueError("use MC for more than 16 spins")
    bits = (np.arange(1 << g.n)[:, None] >> np.arange(g.n)) & 1
    s = (2 * bits - 1).astype(np.int8)
    for i, x in (pins or {}).items():
        if x not in (-1, 1) or not 0 <= i < g.n:
            raise ValueError("invalid pin")
        s = s[s[:, i] == x]
    E = g.energy(s)
    z = -E / T
    p = np.exp(z - z.max())
    logZ = z.max() + np.log(p.sum())
    p /= p.sum()
    return dict(
        states=s,
        p=p,
        mean=p @ s,
        corr=(s.T * p) @ s,
        energy=float(p @ E),
        logZ=float(logZ),
        **observables(g, s, T, p),
    )


def series(g, s):
    s = np.asarray(s)
    m = s.mean(axis=1)
    # Bound temporary edge-index storage when measuring large lattices.
    e = np.concatenate(
        [g.energy(x) for x in np.array_split(s, max(1, (s.size + 999999) // 1000000))]
    )
    return e / g.n, m


def observables(g, s, T, p=None):
    check_temperature(T)
    e, m = series(g, s)

    def avg(a):
        return float(np.average(a, weights=p))

    m2 = avg(m * m)
    return dict(
        e=avg(e),
        abs_m=avg(abs(m)),
        m=avg(m),
        m2=m2,
        cv=g.n * (avg(e**2) - avg(e) ** 2) / T**2,
        chi=g.n * (m2 - avg(m) ** 2) / T,
        chi_abs=g.n * (m2 - avg(abs(m)) ** 2) / T,
        binder=1 - avg(m**4) / (3 * m2 * m2) if m2 else float("nan"),
    )


def ess(a):
    """Conservative integrated time in measurement intervals, Geyer positive pairs."""
    x = np.asarray(a, dtype=np.float64)
    n = len(x)
    x = x - x.mean()
    if n < 4 or x @ x < 1e-24:
        return 0.0
    f = np.fft.rfft(x, n=2 * n)
    c = np.fft.irfft(f * np.conj(f), n=2 * n)[:n]
    c /= c[0]
    pair = c[: n // 2 * 2].reshape(-1, 2).sum(axis=1)
    end = np.nonzero(pair <= 0)[0]
    pair = np.minimum.accumulate(pair[: end[0] if len(end) else len(pair)])
    return n / max(1.0, 2 * pair.sum() - 1.0)


def coloring(g):
    """Two colors for bipartite graphs. Greedy proper coloring otherwise."""
    p, y, _ = g.csr
    a = np.full(g.n, -1, np.int32)
    for root in range(g.n):
        if a[root] != -1:
            continue
        q = [root]
        a[root] = 0
        for u in q:
            for v in y[p[u] : p[u + 1]]:
                if a[v] < 0:
                    q.append(v)
                    a[v] = 1 - a[u]
                elif a[u] == a[v]:
                    a[:] = -1
                    for i in range(g.n):
                        seen = set(a[y[p[i] : p[i + 1]]])
                        a[i] = next(k for k in range(len(seen) + 1) if k not in seen)
                    return a
    return a


@lru_cache(None)
def native():
    for ext in (".so", ".dylib", ".dll"):
        file = Path(__file__).with_name("_chain" + ext)
        if file.exists():
            lib = ct.CDLL(str(file))
            i, P = ct.c_int, ct.c_void_p
            lib.chain.restype = None
            lib.chain.argtypes = [
                i,
                P,
                P,
                P,
                P,
                ct.c_double,
                i,
                i,
                i,
                i,
                ct.c_uint64,
                P,
                P,
                i,
                P,
                P,
                i,
                P,
            ]
            return lib
    return None


@dataclass
class Sample:
    spins: object
    fk: object
    work: int
    backend: str


def simulate(
    g,
    T,
    samples=1000,
    warm=500,
    thin=1,
    method="wolff",
    seed=0,
    initial=None,
    source=None,
    store=True,
    backend="auto",
):
    """One step is one Wolff cluster or one sweep of local updates."""
    check_temperature(T)
    mode = ALGORITHMS.index(method)
    if samples < 1 or warm < 0 or thin < 1 or 2 * (warm + thin * samples) >= 2**31:
        raise ValueError("invalid chain length")
    if backend not in ("auto", "native", "python"):
        raise ValueError(backend)
    if mode == 2 or source is not None:
        _ferro(g)
    if source is not None and not 0 <= source < g.n:
        raise ValueError("invalid source")
    rng = np.random.default_rng(seed)
    if initial is not None and (
        np.shape(initial) != (g.n,) or not np.all(np.isin(initial, [-1, 1]))
    ):
        raise ValueError("initial spins must be +/-1")
    s = np.array(
        initial if initial is not None else rng.choice([-1, 1], g.n), dtype=np.int8, copy=True
    )
    out = np.empty((samples, g.n), np.int8) if store else None
    p, v, w = g.csr
    if mode == 2 and not np.any(w):
        # A single always-flipped site would be periodic under even thinning.
        fk = None if source is None else np.eye(1, g.n, source, dtype=float)[0]
        if store:
            out[:] = rng.choice([-1, 1], out.shape)
        return Sample(out, fk, g.n * samples, "independent")
    color = coloring(g) if mode == 3 else np.zeros(1, dtype=np.int32)
    hits = np.zeros(g.n)
    native_lib = native() if backend != "python" else None
    if native_lib:
        count = ct.c_double(0)

        def ptr(x):
            return x.ctypes.data if x is not None else None

        native_lib.chain(
            g.n,
            ptr(p),
            ptr(v),
            ptr(w),
            ptr(g.h),
            1 / T,
            mode,
            warm,
            thin,
            samples,
            int(seed),
            ptr(s),
            ptr(out),
            -1 if source is None else int(source),
            ptr(hits),
            ptr(color),
            int(color.max()) + 1,
            ct.byref(count),
        )
        return Sample(
            out, hits / samples if source is not None else None, int(count.value), "native"
        )
    if backend == "native":
        raise RuntimeError("build accelerator with python scripts/build_native.py")
    # Readable reference implementation for all algorithms.
    q = -np.expm1(-2 * w / T)

    def cluster(start):
        seen = {start}
        members = [start]
        for i in members:
            for j in range(p[i], p[i + 1]):
                u = v[j]
                if u not in seen and s[u] == s[i] and rng.random() < q[j]:
                    seen.add(u)
                    members.append(u)
        return members

    work = 0
    for step in range(1, warm + thin * samples + 1):
        if mode == 2:
            group = cluster(rng.integers(g.n))
            s[group] *= -1
            work += len(group)
        else:
            if mode == 0:
                order = rng.integers(0, g.n, size=g.n)
            else:
                order = np.argsort(color, kind="stable") if mode == 3 else rng.permutation(g.n)
            for i in order:
                b = g.field(s, i) / T
                if mode == 0:
                    if rng.random() < 0.95 and rng.random() < np.exp(min(0.0, -2 * s[i] * b)):
                        s[i] *= -1
                else:
                    s[i] = 1 if rng.random() < 0.5 * (1 + np.tanh(b)) else -1
            work += g.n
        if step > warm and (step - warm) % thin == 0:
            if store:
                out[(step - warm) // thin - 1] = s
            if source is not None:
                hits[cluster(source)] += 1
    return Sample(out, hits / samples if source is not None else None, work, "python")


def response(g, T, source=0, samples=2048, seed=0, method="auto"):
    """Conditional magnetization given s_source=+1. FK needs an unpinned zero-field ensemble."""
    if method == "exact" or (g.n <= 16 and method == "auto"):
        return exact(g, T, {source: 1})["mean"]
    if method not in ("auto", "fk"):
        raise ValueError(method)
    # This convenience path always uses Wolff. Large sweeps use reference.py.
    return simulate(
        g,
        T,
        samples,
        80 + min(2000, 3 * g.n),
        method="wolff",
        source=source,
        store=False,
        seed=seed,
    ).fk


def bp(g, T, observed=None, steps=64, damping=0.2, tol=1e-11, return_info=False):
    """Sum-product on directed edges, exact on trees at convergence."""
    check_temperature(T)
    if not 0 <= damping < 1 or steps < 1:
        raise ValueError("invalid BP options")
    obs = np.zeros(g.n) if observed is None else np.asarray(observed, float)
    if obs.shape != (g.n,) or not np.isin(obs, [-1, 0, 1]).all():
        raise ValueError("observed must use -1/0/+1")
    src, dst = np.concatenate((g.edges, g.edges[:, ::-1])).T
    m = len(g.edges)
    K = np.tanh(np.tile(g.J, 2) / T)
    u = np.zeros(len(src))
    for it in range(1, steps + 1):
        field = g.h / T + np.bincount(dst, weights=u, minlength=g.n)
        cavity = field[src] - np.concatenate((u[m:], u[:m]))
        incoming = np.where(obs[src] != 0, obs[src], np.tanh(cavity))
        new = np.arctanh(np.clip(K * incoming, -1 + 1e-14, 1 - 1e-14))
        err = float(np.max(np.abs(new - u), initial=0))
        u = damping * u + (1 - damping) * new
        if err < tol:
            break
    pred = np.tanh(g.h / T + np.bincount(dst, weights=u, minlength=g.n))
    pred = np.where(obs != 0, obs, pred)
    return (pred, it, err) if return_info else pred

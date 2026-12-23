"""Block proposals and Metropolis correction, reference version and fast regular-grid specialisation."""

import ctypes as ct

import numpy as np
import torch

from .models import NeuralBP, tensors
from .physics import check_temperature, native


def mh_log_accept(delta_E, T, log_q_forward, log_q_reverse):
    """Used for state-independent block/order selection; works for a batch."""
    check_temperature(T)
    return np.minimum(0.0, -np.asarray(delta_E) / T + log_q_reverse - log_q_forward)


@torch.inference_mode()
def propose(model, g, T, states, block, autoregressive, rng, forced=None):
    """Draw q(new|outside) and score both new and old under this identical proposal."""
    device = next(model.parameters()).device
    block = np.asarray(block, int)
    s = np.asarray(states, dtype=np.int8)
    if s.ndim != 2 or s.shape[1] != g.n or not np.isin(s, [-1, 1]).all():
        raise ValueError("invalid states")
    if (
        block.ndim != 1
        or not len(block)
        or len(set(block)) != len(block)
        or block.min() < 0
        or block.max() >= g.n
    ):
        raise ValueError("invalid block")
    e, k = tensors(g, T, device)
    B = len(s)
    cand = s.copy()
    x = np.vstack((s, s))
    x[:, block] = 0
    logp = np.zeros(2 * B)
    for sites in [block[i : i + 1] for i in range(len(block))] if autoregressive else [block]:
        obs = torch.tensor(x, dtype=k.dtype, device=device)
        p = (
            model(e, k.expand(2 * B, -1), obs)[:, sites.tolist()]
            .sigmoid()
            .cpu()
            .numpy()
            .astype(float)
        )
        p = np.clip(p, 1e-6, 1 - 1e-6)
        draws = (
            np.where(rng.random((B, len(sites))) < p[B:], 1, -1)
            if forced is None
            else forced[:, sites]
        )
        cand[:, sites] = draws
        x[:B, sites] = s[:, sites]
        x[B:, sites] = draws
        logp += np.where(x[:, sites] > 0, np.log(p), np.log1p(-p)).sum(axis=1)
    return cand, logp[B:], logp[:B]


def sample_mh(model, g, T, states, block, rng, autoregressive=False):
    cand, qnew, qold = propose(model, g, T, states, block, autoregressive, rng)
    alpha = mh_log_accept(g.energy(cand) - g.energy(states), T, qnew, qold)
    accept = np.log(rng.random(len(states))) < alpha
    return np.where(accept[:, None], cand, states), accept


def sample(
    model, g, T, seed=11, samples=1024, warm=512, block=4, ar=False, backend="auto", local=0.1
):
    """Return sampled states and acceptance statistics on any zero-field graph.

    The portable fallback selects an ordered subset uniformly without replacement.
    The faster 4-regular implementation uses a random BFS block instead.
    """
    from .physics import simulate

    check_temperature(T)
    if samples < 1 or warm < 0 or block < 1 or block > g.n or not 0 <= local <= 1:
        raise ValueError("invalid sample configuration")
    if backend not in ("auto", "native", "python") or np.any(g.h):
        raise ValueError("choose a valid backend and a zero-field graph")
    if backend == "native" or (
        backend == "auto"
        and native()
        and isinstance(model, NeuralBP)
        and np.all(g.J == 1)
        and np.all(np.diff(g.csr[0]) == 4)
    ):
        return fast_mh(model, g, T, seed, samples, warm, block, ar, local=local)
    rng = np.random.default_rng(seed)
    states = rng.choice([-1, 1], (1, g.n)).astype(np.int8)
    out = np.empty((samples, g.n), dtype=np.int8)
    stats = np.zeros(5)
    for step in range(warm + samples):
        if rng.random() < local:
            states = simulate(
                g,
                T,
                1,
                warm=0,
                method="heatbath",
                seed=int(rng.integers(2**31)),
                initial=states[0],
                backend="python",
            ).spins
        else:
            sites = rng.choice(g.n, block, replace=False)
            states, accept = sample_mh(model, g, T, states, sites, rng, ar)
            stats[0] += 1
            stats[1] += accept[0]
        if step >= warm:
            out[step - warm] = states[0]
    return out, stats


def compile_regular(model, g, T):
    """Collapse static edge features to a small table for uniform zero-field grids."""
    check_temperature(T)
    if (
        not isinstance(model, NeuralBP)
        or not np.all(g.J == 1.0)
        or np.any(g.h)
        or not np.all(np.diff(g.csr[0]) == 4)
    ):
        raise ValueError("fast path requires degree four, J=1, h=0 and NeuralBP")
    k = 1 / T
    net = model

    def weights(layer):
        return [p.detach().cpu().numpy().astype(np.float64) for p in layer.parameters()]

    a, b, c, d = weights(net.gate)
    table = []
    for i in range(5):
        for j in range(5):
            x = a @ np.array([k, 1.0, 1.0, 2 * k, 2 * k, i / 4, j / 4]) + b
            delta = float((c @ (x / (1 + np.exp(-x))) + d)[0])
            table.append(np.tanh(k * np.exp(0.8 * np.tanh(delta))))
    a, b, c, d = weights(net.readout)
    # Interleave per-hidden-unit inputs to simplify the inner loop.
    read = np.column_stack((a, b, c[0])).ravel()
    return np.ascontiguousarray(np.r_[table, read, d], dtype=np.float64)


def fast_mh(model, g, T, seed, samples, warm, block, ar=False, forced=None, order=None, local=0.1):
    """Optional native specialization. forced=(old,new) returns proposal log probabilities."""
    if native() is None:
        raise RuntimeError("run python scripts/build_native.py to enable the fast benchmark")
    if not 1 <= block <= g.n or min(samples, warm) < 0 or not 0 <= local <= 1:
        raise ValueError("bad simulation configuration")
    tab = compile_regular(model, g, T)
    width = (len(tab) - 26) // 7
    v = g.csr[1]
    out = np.empty((0 if forced is not None else samples, g.n), np.int8)
    info = np.zeros(5)
    fun = native().regular
    i, P, F = ct.c_int, ct.c_void_p, ct.c_double
    fun.argtypes = [i, P, F, i, i, P, i, i, i, i, ct.c_uint64, P, P, P, P, F]
    fun.restype = None
    pair = seq = None
    if forced is not None:
        if order is None:
            raise ValueError("supply a block order")
        pair = np.ascontiguousarray(forced, dtype=np.int8)
        seq = np.ascontiguousarray(order, dtype=np.int32)
        if (
            pair.shape != (2, g.n)
            or not np.isin(pair, [-1, 1]).all()
            or seq.shape != (block,)
            or len(set(seq)) != block
            or seq.min() < 0
            or seq.max() >= g.n
        ):
            raise ValueError("invalid forced proposal")

    def ptr(x):
        return x.ctypes.data if x is not None else None

    fun(
        g.n,
        ptr(v),
        1 / T,
        width,
        model.steps,
        ptr(tab),
        samples,
        warm,
        block,
        int(ar),
        int(seed),
        ptr(out),
        ptr(info),
        ptr(pair),
        ptr(seq),
        local,
    )
    return out, info

"""Out-of-time masked roll-call experiment. No names, parties, NOMINATE or 'prob' fields."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .inverse import load_pair, pair_infer, pseudo_likelihood
from .io import config, signature, store_npz, table, write_json


def read(data):
    vfile = data / "S117_votes.csv"
    rfile = data / "S117_rollcalls.csv"

    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    dates = {int(r["rollnumber"]): r["date"] for r in rows(rfile)}
    rolls = sorted(dates, key=lambda k: (dates[k], k))
    keys = {r: i for i, r in enumerate(rolls)}
    day = np.array([dates[r] for r in rolls])
    split1 = day[int(0.70 * len(day))]
    split2 = day[int(0.85 * len(day))]
    train = day < split1
    valid = (day >= split1) & (day < split2)
    test = day >= split2
    records = rows(vfile)
    ids = sorted({int(r["icpsr"]) for r in records})
    people = {v: i for i, v in enumerate(ids)}
    s = np.zeros((len(rolls), len(ids)), dtype=np.int8)
    used = set()
    for r in records:
        if r["chamber"] != "Senate" or r["congress"] != "117":
            raise ValueError("unexpected vote source")
        i = keys[int(r["rollnumber"])]
        j = people[int(r["icpsr"])]
        if (i, j) in used:
            raise ValueError("duplicate vote")
        used.add((i, j))
        s[i, j] = {"1": 1, "6": -1}.get(r["cast_code"], 0)
    # Define the panel strictly before looking at validation or test attendance.
    keep = (s[train] != 0).mean(axis=0) >= 0.80
    split = {"train": train, "validation": valid, "test": test}
    meta = dict(
        sha256={p.name: signature(p) for p in [vfile, rfile]},
        records=len(records),
        ids=len(ids),
        panel=int(keep.sum()),
        voted=int(np.count_nonzero(s)),
        eligible=int(np.count_nonzero(s[:, keep])),
        splits={
            k: dict(first=day[b][0], last=day[b][-1], rolls=int(b.sum())) for k, b in split.items()
        },
    )
    panels = [s[b][:, keep].astype(float) for b in split.values()]
    return panels, meta


def hide(s, seed, fraction=0.2):
    rng = np.random.default_rng(seed)
    masked = s.copy()
    target = np.zeros(s.shape, bool)
    for i, row in enumerate(s):
        sites = np.flatnonzero(row)
        if len(sites) > 1:
            target[
                i, rng.choice(sites, size=max(1, round(len(sites) * fraction)), replace=False)
            ] = True
    masked[target] = 0
    return masked, target


def ridge_independent(s, lam, steps=250):
    """Independent nodewise logistic regressions, L2 penalty and unpenalized intercept."""
    m, n = s.shape
    design = np.column_stack((s, np.ones(m)))
    x = np.zeros((n + 1, n))
    y = x.copy()
    eta = 1.0 / (np.linalg.eigvalsh(design.T @ design / m)[-1] + lam)
    for k in range(steps):
        grad = design.T @ ((np.tanh(design @ y) - s) * (s != 0)) / m
        grad[:-1] += lam * y[:-1]
        nxt = y - eta * grad
        np.fill_diagonal(nxt, 0)
        y = nxt + (nxt - x) * (k / (k + 3))
        x = nxt
    return x[:-1], x[-1]


def low_rank(x, mu, basis):
    out = []
    for row in x:
        seen = row != 0
        A = basis[:, seen]
        z = np.linalg.solve(A @ A.T + 0.02 * np.eye(len(A)), A @ (row[seen] - mu[seen]))
        out.append(mu + z @ basis)
    return np.asarray(out)


def score(prob, actual, target):
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    y = (actual + 1) / 2
    ll = -y * np.log(p) - (1 - y) * np.log1p(-p)

    def metrics(x):
        return float(np.mean(x[target]))

    return dict(
        nll=metrics(ll), accuracy=metrics((p >= 0.5) == (y == 1)), brier=metrics((p - y) ** 2)
    )


def graph_scores(train, folder, seeds):
    counts = (train != 0).astype(float)
    C = (train.T @ train) / np.maximum(1, counts.T @ counts)
    np.fill_diagonal(C, 1)
    # Score graphs once, before creating any held-out masks.
    models = [load_pair(folder / f"pair_{i}.pt") for i in seeds]
    return np.mean([pair_infer(net, C, len(train))[0] for net in models], axis=0)


def evaluate(data, models, out, seeds):
    torch.set_num_threads(1)
    (train, val, test), meta = read(data)
    print(meta, flush=True)
    mu = train.sum(0) / (np.sum(train != 0, 0) + 2)
    X = np.where(train == 0, 0, train - mu)
    basis = np.linalg.svd(X, full_matrices=False)[2]
    gnn = graph_scores(train, models, seeds)

    def sigmoid(x):
        return 0.5 * (1 + np.tanh(x))

    def fraction(x):
        return ((x > 0).sum(1, keepdims=True) + 1) / ((x != 0).sum(1, keepdims=True) + 2)

    def linear(w, b):
        return lambda s: sigmoid(s @ w + b)

    def lowrank(k, scale):
        return lambda s: sigmoid(scale * low_rank(s, mu, basis[:k]))

    modelspec = {
        "majority": [("laplace", lambda x: np.broadcast_to(fraction(x), x.shape))],
        "history": [("personal", lambda x: np.broadcast_to((1 + mu) / 2, x.shape))],
        "low_rank": [
            (f"k={k},a={a}", lowrank(k, a)) for k in (2, 4, 8, 16) for a in (1.0, 2.0, 3.0)
        ],
        "logistic": [],
        "Ising_L1": [],
        "GNN_graph_PL": [],
    }
    weights = {}
    for lam in (0.01, 0.05, 0.2):
        modelspec["logistic"].append((f"ridge={lam}", linear(*ridge_independent(train, lam))))
    for lam in (0.002, 0.01, 0.03):
        W, b = pseudo_likelihood(train, reg=lam, iterations=250, bias=True)
        weights["Ising_L1", f"l1={lam}"] = W
        modelspec["Ising_L1"].append((f"l1={lam}", linear(W, b)))
    for degree in (5, 10, 20, 40):
        idx = np.triu_indices(len(mu), 1)
        threshold = np.sort(gnn[idx])[-len(mu) * degree // 2]
        allowed = gnn >= threshold
        W, b = pseudo_likelihood(
            train, reg=0.05, iterations=250, bias=True, mask=allowed, penalty="l2"
        )
        weights["GNN_graph_PL", f"degree={degree}"] = W
        modelspec["GNN_graph_PL"].append((f"degree={degree}", linear(W, b)))
    # Exploratory controls. Lock density to 40 (the GNN validation choice
    # on the Senate panel) and reuse the identical symmetric ridge solver.
    observed = (train != 0).astype(float)
    corr = np.abs(train.T @ train / np.maximum(1, observed.T @ observed))
    ix = np.triu_indices(len(mu), 1)
    budget = min(len(ix[0]), len(mu) * 40 // 2)
    for key, rank in (
        ("corr_graph_PL", corr),
        ("random_graph_PL", np.random.default_rng(277).random(corr.shape)),
        ("full_ridge_PL", None),
    ):
        keep = None
        if rank is not None:
            keep = np.zeros_like(corr, dtype=bool)
            keep[ix[0][np.argsort(-rank[ix])[:budget]], ix[1][np.argsort(-rank[ix])[:budget]]] = (
                True
            )
            keep = keep | keep.T
        W, b = pseudo_likelihood(
            train, reg=0.05, iterations=250, bias=True, mask=keep, penalty="l2"
        )
        modelspec[key] = [("degree=40" if rank is not None else "full", linear(W, b))]
    # Only masked validation outcomes select hyperparameters. Never refit on test votes.
    masked = [hide(val, 1000 + i) for i in seeds]
    selected = {}
    validation = []
    for name, candidates in modelspec.items():
        errors = []
        for opts, fn in candidates:
            nll = np.mean([score(fn(x), val, target)["nll"] for x, target in masked])
            validation.append(dict(method=name, parameters=opts, nll=float(nll)))
            errors.append(nll)
        selected[name] = candidates[np.argmin(errors)]
    table(out / "vote_validation.csv", validation)
    results = []
    daily = []
    for seed in seeds:
        x, tgt = hide(test, seed + 7000)
        for name, (options, model) in selected.items():
            probs = np.clip(model(x), 1e-6, 1 - 1e-6)
            results.append(
                dict(
                    method=name,
                    params=options,
                    seed=seed,
                    n=int(tgt.sum()),
                    **score(probs, test, tgt),
                )
            )
            ll = -np.log(np.where(test == 1, probs, 1 - probs)) * tgt
            for k, row in enumerate(ll):
                daily.append(
                    dict(
                        method=name,
                        seed=seed,
                        roll=k,
                        total_loss=float(row.sum()),
                        n=int(tgt[k].sum()),
                    )
                )
    table(out / "votes.csv", results)
    table(out / "vote_rolls.csv", daily)
    write_json(
        out / "votes.json",
        dict(**meta, selected={k: v[0] for k, v in selected.items()}, seeds=seeds),
    )
    store_npz(
        out / "vote_graph.npz",
        dict(gnn=gnn, **{k: weights[k, selected[k][0]] for k in ("Ising_L1", "GNN_graph_PL")}),
    )
    for name in selected:
        print(
            name,
            selected[name][0],
            np.round(
                [
                    np.mean([r[m] for r in results if r["method"] == name])
                    for m in ("nll", "accuracy", "brier")
                ],
                4,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/social"))
    parser.add_argument("--config", default="research")
    a = parser.parse_args()
    evaluate(a.data, a.models, a.out, config(a.config)["seeds"])

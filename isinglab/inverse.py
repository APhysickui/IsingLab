"""Learn a symmetric interaction matrix without seeing the true graph."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graph import Graph
from .invdata import TEST_FAMILIES, correlation, features
from .io import config, machine, signature, store_npz, table, write_json
from .physics import ess
from .train import save


class PairNet(nn.Module):
    """A permutation-equivariant edge GNN on the complete candidate graph."""

    def __init__(self, width=24, paths=True):
        super().__init__()
        self.paths = paths
        self.enc = nn.Sequential(
            nn.Linear(12, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.path = nn.Linear(width, 4)
        self.head = nn.Sequential(nn.Linear(width * 2 + 4, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x):
        n = x.size(1)
        mask = 1 - torch.eye(n, device=x.device, dtype=x.dtype)
        h = self.enc(x) * mask[None, :, :, None]
        if self.paths:
            node = h.sum(2) / (n - 1)
            agg = node[:, :, None, :] + node[:, None, :, :]
            # Learn four length-two path kernels and aggregate over intermediate sites.
            z = self.path(h).tanh().permute(0, 3, 1, 2) * mask
            two = (z @ z.transpose(-1, -2)).permute(0, 2, 3, 1) / (n - 2)
        else:
            agg = torch.zeros_like(h)
            two = h.new_zeros((*h.shape[:-1], 4))
        raw = self.head(torch.cat([h, agg, two], dim=-1))
        raw = (raw + raw.transpose(1, 2)) * 0.5
        return raw[..., 0], raw[..., 1]


def average_precision(truth, score):
    """Non-interpolated AP. Evaluate all ties together, including all-equal scores."""
    y = np.asarray(truth, dtype=bool).ravel()
    v = np.asarray(score).ravel()
    if not np.all(np.isfinite(v)) or not y.any() or len(y) != len(v):
        raise ValueError("AP requires positive labels and finite scores")
    o = np.argsort(-v, kind="stable")
    ends = np.flatnonzero(np.r_[v[o][:-1] != v[o][1:], True])
    tp = np.cumsum(y[o])[ends]
    return float(np.dot(tp / (ends + 1), np.diff(np.r_[0, tp])) / tp[-1])


def upper(n):
    return np.triu_indices(n, 1)


def objectives(net, x, y):
    score, bond = net(x)
    n = x.shape[1]
    r = torch.triu_indices(n, n, 1, device=x.device)
    label = y[:, r[0], r[1]]
    score, bond = score[:, r[0], r[1]], bond[:, r[0], r[1]]
    binary = (label != 0).float()
    loss = F.binary_cross_entropy_with_logits(score, binary)
    reg = F.smooth_l1_loss(bond, label, reduction="none", beta=0.12)
    return loss + 0.35 * (reg * binary).sum() / binary.sum().clamp_min(1), score, binary


def train(cfg, data, folder, device, paths=True):
    torch.set_num_threads(2)
    spec = cfg["inverse"]
    prefix = "pair" if paths else "independent"
    folder.mkdir(parents=True, exist_ok=True)
    dataset = []
    digests = {}
    for split in ("train", "val"):
        path = Path(data) / f"inverse_{split}.npz"
        digests[split] = signature(path)
        with np.load(path) as z:
            dataset.append([torch.tensor(z[key], device=device) for key in ("X", "Y")])
    (x, y), (vx, vy) = dataset
    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        model = PairNet(paths=paths).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, spec["iterations"], eta_min=0.0004)
        path = folder / f"{prefix}_{seed}.pt"
        state = path.with_suffix(".resume")
        best = np.inf
        rows = []
        start = 0
        elapsed = 0
        if state.exists():
            prev = torch.load(state, weights_only=True, map_location=device)
            if prev["digests"] != digests or prev["cfg"] != spec:
                raise ValueError("incompatible dataset or configuration")
            opt.load_state_dict(prev["opt"])
            sched.load_state_dict(prev["sched"])
            model.load_state_dict(prev["state"])
            start, best, rows, elapsed = prev["step"], prev["best"], prev["curve"], prev["seconds"]
            torch.set_rng_state(prev["random"].cpu())
        if start == spec["iterations"] and path.exists():
            continue
        tic = time.perf_counter()
        for i in range(start + 1, spec["iterations"] + 1):
            model.train()
            idx = torch.randint(len(x), (spec["batch"],))
            loss, _, _ = objectives(model, x[idx], y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if i == 1 or i % 100 == 0 or i == spec["iterations"]:
                model.eval()
                with torch.no_grad():
                    val, score, truth = objectives(model, vx, vy)
                    ap = float(
                        np.mean(
                            [
                                average_precision(t, s)
                                for t, s in zip(truth.cpu().numpy(), score.cpu().numpy())
                            ]
                        )
                    )
                elapsed_now = elapsed + time.perf_counter() - tic
                rows.append(
                    dict(
                        step=i,
                        train=float(loss.detach()),
                        val=float(val),
                        AP=ap,
                        seconds=elapsed_now,
                    )
                )
                common = dict(
                    state=model.state_dict(),
                    seed=seed,
                    digests=digests,
                    paths=paths,
                    cfg=spec,
                    step=i,
                )
                if float(val) < best:
                    best = float(val)
                    save(dict(**common, AP=ap), path)
                save(
                    dict(
                        **common,
                        opt=opt.state_dict(),
                        sched=sched.state_dict(),
                        curve=rows,
                        best=best,
                        random=torch.get_rng_state(),
                        seconds=elapsed_now,
                    ),
                    state,
                )
                table(path.with_suffix(".csv"), rows)
                print(prefix, seed, i, round(ap, 4), round(elapsed_now, 2), flush=True)
        write_json(
            path.with_suffix(".json"),
            dict(machine=machine(), cfg=spec, seconds=elapsed_now, digests=digests),
        )


def load_pair(path):
    p = torch.load(path, map_location="cpu", weights_only=True)
    model = PairNet(paths=p["paths"])
    model.load_state_dict(p["state"])
    return model.eval()


@torch.inference_mode()
def pair_infer(model, c, m):
    x = torch.from_numpy(features(c, m)[None])
    score, value = model(x)
    prob = score.sigmoid()[0].numpy().copy()
    np.fill_diagonal(prob, 0)
    return prob, prob * value[0].numpy()


def pseudo_likelihood(s, reg=None, iterations=100, bias=False, mask=None, penalty="l1", tol=1.0e-6):
    """Symmetric, convex conditional NLL. 0 marks missing predictors and outcomes."""
    s = np.asarray(s, dtype=float)
    m, n = s.shape
    if not np.isin(s, [-1, 0, 1]).all() or not m:
        raise ValueError("use +/-1 spins or masked zeros")
    if mask is not None and (mask.shape != (n, n) or not np.allclose(mask, mask.T)):
        raise ValueError("edge mask must be symmetric")
    if penalty not in ("l1", "l2"):
        raise ValueError("choose l1/l2")
    lam = 0.24 * np.sqrt(np.log(n) / m) if reg is None else reg
    design = np.column_stack((s, np.ones(m))) if bias else s
    eta = 1.0 / max(float(np.linalg.eigvalsh(design.T @ design / m)[-1]), 1e-8)
    x = np.zeros((n + int(bias), n))
    momentum = x.copy()
    b = 1.0
    known = s != 0
    for _ in range(iterations):
        d = design.T @ ((np.tanh(design @ momentum) - s) * known) / m
        x1 = momentum - eta * d
        W = (x1[:n] + x1[:n].T) * 0.5
        if penalty == "l1":
            W = np.sign(W) * np.maximum(abs(W) - eta * lam, 0)
        else:
            W /= 1 + eta * lam
        if mask is not None:
            W *= mask
        np.fill_diagonal(W, 0)
        x1[:n] = W
        if np.max(abs(x - x1)) < tol:
            x = x1
            break
        b1 = 0.5 * (1 + np.sqrt(1 + 4 * b * b))
        momentum = x1 + (x1 - x) * (b - 1) / b1
        x, b = x1, b1
    return x[:n], x[n] if bias else np.zeros(n)


def infer(s, model=None):
    c = correlation(s)
    n = len(c)
    raw = c - np.eye(n)
    mf = -np.linalg.inv(c + np.eye(n) * (0.04 + 0.35 * np.sqrt(n / len(s))))
    np.fill_diagonal(mf, 0)
    pl, _ = pseudo_likelihood(s)
    out = {
        "correlation": (np.abs(raw), raw),
        "ridge_mf": (np.abs(mf), mf),
        "L1_PL": (np.abs(pl), pl),
    }
    if model is not None:
        out["GNN"] = pair_infer(model, c, len(s))
    return out


def evaluate(cfg, folder, tdir, out):
    torch.set_num_threads(1)
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in cfg["seeds"]:
        m = load_pair(folder / f"pair_{seed}.pt")
        path = folder / f"independent_{seed}.pt"
        baseline = load_pair(path) if path.exists() else None
        for family in TEST_FAMILIES:
            for j, t in enumerate(cfg["inverse"]["temperatures"]):
                with np.load(tdir / f"{family}_{seed}_{j}.npz") as data:
                    s = data["spins"]
                    g = Graph(s.shape[1], data["edges"])
                    if not np.isclose(t, data["T"]):
                        raise ValueError("test dataset/config mismatch")
                edge = upper(g.n)
                truth = g.adjacency()[edge] / t
                present = truth != 0
                for count in cfg["inverse"]["sizes"]:
                    states = s[:count]
                    results = infer(states, m)
                    if baseline:
                        results["pair_mlp"] = pair_infer(baseline, correlation(states), len(states))
                    n_eff = ess(abs(states.mean(1)))
                    for model, (prob, coupling) in results.items():
                        pred = coupling[edge]
                        ap = average_precision(present, prob[edge])
                        item = dict(
                            family=family,
                            seed=seed,
                            T=t,
                            M=count,
                            method=model,
                            ap=ap,
                            density=float(present.mean()),
                            K_rmse=np.mean((pred - truth) ** 2) ** 0.5,
                            K_edge_mae=np.mean(abs(pred[present] - truth[present])),
                            ess_abs=n_eff,
                            abs_m=float(abs(states.mean(1)).mean()),
                        )
                        rows.append(item)
                    if family == "karate":
                        p, K = results["GNN"]
                        store_npz(
                            target / f"karate_{seed}_{j}_{count}.npz",
                            dict(
                                prob=p,
                                K=K,
                                corr=correlation(states),
                                T=t,
                                seed=seed,
                                M=count,
                                truth=g.adjacency(),
                                l1=results["L1_PL"][1],
                                ap=average_precision(present, p[edge]),
                            ),
                        )
            print("tested", seed, family, len(rows), flush=True)
        table(target / "inverse.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["train", "ablate", "evaluate"])
    p.add_argument("--config", default="research")
    p.add_argument("--data", default="data")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--test-folder", type=Path, default=Path("artifacts/inverse_data"))
    p.add_argument("--out", default="artifacts/inverse")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = config(a.config)
    if a.seeds:
        cfg["seeds"] = a.seeds
    if a.task == "evaluate":
        evaluate(cfg, a.models, a.test_folder, a.out)
    else:
        train(cfg, a.data, a.models, a.device, paths=a.task == "train")

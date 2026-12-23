"""Second iteration: 2-D square-lattice correlation with a finite-size scaling prior.

Only the zero-field ferromagnet with one pinned spin is supported. This is a
supervised interpolation, not a theorem for diluted lattices. No target
temperatures, snapshots or reference responses are used as inference inputs.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graph import Graph
from .io import config, machine, signature, table, write_json
from .models import directed, reduce_sum
from .reference import name
from .train import save


class ScaleNet(nn.Module):
    def __init__(self, local=True, width=12, variant="scale"):
        super().__init__()
        self.local = local
        self.variant = variant
        self.thermal = nn.Parameter(torch.tensor([0.7, 0.9, 0.0]))
        self.node = nn.Linear(3, width)
        self.update = nn.Linear(2 * width, width)
        self.head = nn.Sequential(nn.Linear(width + 6, 24), nn.SiLU(), nn.Linear(24, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, e, K, d, source):
        n = d.shape[1]
        i, j, k = directed(e, K)
        present = (k > 0).float()
        deg = reduce_sum(present, j, n) * 0.25
        strength = reduce_sum(k, j, n) * 0.25
        count = present.sum(1, keepdim=True).clamp_min(1)
        mean = k.sum(1, keepdim=True) / count
        cv2 = (
            ((k - mean) ** 2 * present).sum(1, keepdim=True)
            / count
            / mean.square().clamp_min(1.0e-8)
        )
        p = 1 - count / (4 * n)
        # Effective coupling. Homogeneous square at p=0 is exactly anchored.
        a, b, c = F.softplus(self.thermal).unbind()
        eff = mean * torch.exp(-p * (a + b * p) - c * cv2)
        # Yang's magnetization squared tends to (1-sinh(2K)^(-4))^1/4.
        # Analytically continue the scaling variable with a bounded high-T slope.
        logq = 4 * torch.log(torch.sinh((2 * eff).clamp(1.0e-5, 10)))
        v = torch.where(logq >= 0, -torch.expm1(-logq.clamp_min(0)), logq)
        r = d.clamp_min(1)
        h = self.node(torch.stack([deg, strength, strength / (mean + 1.0e-6)], -1)).tanh()
        if self.local:
            for _ in range(0 if self.variant == "degree" else 3):
                agg = reduce_sum(h[:, i, :] * k[..., None], j, n) * 0.25
                h = self.update(torch.cat([h, agg], dim=-1)).tanh()
            h = (h + h.gather(1, source[:, None, None].expand(-1, 1, h.shape[2]))) * 0.5
            local_weight = (1 - deg) + (1 - deg.gather(1, source[:, None]))
        else:
            h = torch.zeros_like(h)
            local_weight = torch.zeros_like(r)
        global_x = torch.stack(
            [
                1 / r,
                r / (n**0.5),
                torch.tanh(r * v),
                v.expand_as(r),
                p.expand_as(r),
                mean.expand_as(r),
            ],
            -1,
        )
        if self.variant == "distance":
            # Same nonlocal information and hidden width, without Yang's formula
            # or the fixed critical exponent. Scale distances using training units.
            global_x = torch.stack(
                [
                    1 / r,
                    r / (n**0.5),
                    torch.log1p(r),
                    cv2.expand_as(r),
                    p.expand_as(r),
                    mean.expand_as(r),
                ],
                -1,
            )
        u, z = self.head(torch.cat((global_x, h), -1)).unbind(-1)
        if self.variant == "distance":
            return torch.where(
                d == 0, 1.0, torch.where(d < 0, 0.0, torch.sigmoid(u + z * local_weight))
            )
        scale = 0.32 * torch.exp(1.65 * torch.tanh(u))
        # At v=0 this behaves as r^{-1/4}. At v>0, recover an ordered tail.
        value = (F.softplus(r * v / scale) * scale / r).clamp_min(1.0e-24) ** 0.25
        adj = 1.0 + 0.65 * torch.tanh(z) * (0.25 / r + local_weight)
        return torch.where(d == 0, 1.0, torch.where(d < 0, 0.0, (value * adj).clamp(0.0, 1.0)))


def spatial_dataset(path):
    result = []
    with np.load(path) as z:
        for key in sorted(k[:-2] for k in z if k.endswith("_K")):
            if not key.startswith("d2"):
                continue
            edge = z[key + "_edges"]
            K = z[key + "_K"]
            obs = z[key + "_obs"][:, 0]
            n = obs.shape[1]
            src = np.argmax(obs, 1)
            D = np.stack([Graph(n, edge[row > 0]).distances(int(i)) for row, i in zip(K, src)])
            result.append(
                [
                    torch.tensor(edge.T.copy(), dtype=torch.long),
                    torch.from_numpy(K),
                    torch.tensor(D, dtype=torch.float),
                    torch.from_numpy(src),
                    torch.from_numpy(z[key + "_target"][:, 0]),
                ]
            )
    return result


def train(cfg, data, out, iters=1200, controls=False):
    train_data = spatial_dataset(data / "base_train.npz")
    val = spatial_dataset(data / "base_val.npz")
    archs = (
        [("degree", True), ("distance", True)]
        if controls
        else [("scale", True), ("scale_global", False)]
    )
    for seed in cfg["seeds"]:
        for label, local in archs:
            path = out / f"{label}_{seed}.pt"
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = ScaleNet(local, variant=label)
            opt = torch.optim.AdamW(model.parameters(), lr=0.007, weight_decay=0.0001)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.0005)
            best = 1.0e9
            tic = time.perf_counter()
            rows = []
            for it in range(1, iters + 1):
                e, k, d, s, y = train_data[rng.integers(len(train_data))]
                idx = torch.randint(len(k), (48,))
                pred = model(e, k[idx], d[idx], s[idx])
                loss = F.smooth_l1_loss(pred, y[idx], beta=0.045)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if it % 100 == 0 or it == 1 or it == iters:
                    with torch.no_grad():
                        mae = float(
                            torch.stack(
                                [
                                    (model(E, K, D, S) - Y).abs()[D != 0].mean()
                                    for E, K, D, S, Y in val
                                ]
                            ).mean()
                        )
                    rows.append(
                        dict(
                            step=it,
                            train=loss.item(),
                            pin_mae=mae,
                            seconds=time.perf_counter() - tic,
                        )
                    )
                    if mae < best:
                        best = mae
                        save(
                            dict(
                                state=model.state_dict(),
                                local=local,
                                variant=label,
                                step=it,
                                seed=seed,
                                mae=mae,
                            ),
                            path,
                        )
            print(
                label, seed, "MAE", round(best, 5), round(time.perf_counter() - tic, 1), flush=True
            )
            table(path.with_suffix(".csv"), rows)
            write_json(
                path.with_suffix(".json"),
                dict(
                    seed=seed,
                    best=best,
                    steps=iters,
                    source=signature(data / "base_train.npz"),
                    seconds=time.perf_counter() - tic,
                    machine=machine(),
                ),
            )


def load_scale(path):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    model = ScaleNet(payload["local"], variant=payload.get("variant", "scale"))
    model.load_state_dict(payload["state"])
    return model.eval()


@torch.inference_mode()
def predict_scale(model, edges, T, d, source):
    e = torch.tensor(edges.T.copy(), dtype=torch.long)
    temp = torch.as_tensor(np.atleast_1d(T), dtype=torch.float)
    dist = torch.tensor(d, dtype=torch.float).expand(len(temp), -1)
    src = torch.full((len(temp),), int(source), dtype=torch.long)
    return model(e, (1 / temp[:, None]).expand(-1, e.shape[1]), dist, src).numpy()


def evaluate(cfg, folder, ref, out, controls=False):
    rows = []
    c = cfg["transfer"]
    for seed in cfg["seeds"]:
        for model_name in (
            ("degree", "distance", "prior") if controls else ("scale", "scale_global")
        ):
            model = (
                ScaleNet(False)
                if model_name == "prior"
                else load_scale(folder / f"{model_name}_{seed}.pt")
            )
            for L, d in c["sizes"]:
                if d != 2:
                    continue
                for drop in c["drop"]:
                    with np.load(ref / name(L, d, drop, seed)) as z:
                        dist = z["dist"]
                        T = z["T"]
                        truth = z["pair"].mean(1)
                        source = int(z["source"])
                        edges = z["edges"]
                    tic = time.perf_counter()
                    pred = predict_scale(model, edges, T, dist, source)
                    elapsed = (time.perf_counter() - tic) * 1000 / len(T)
                    for i, t in enumerate(T):
                        diff = abs(pred[i] - truth[i])

                        def score(mask):
                            return float(diff[mask].mean()) if mask.any() else None

                        far = dist >= max(4, int(np.ceil(0.5 * dist.max())))
                        rows.append(
                            dict(
                                method=model_name,
                                L=L,
                                d=2,
                                N=L * L,
                                drop=drop,
                                seed=seed,
                                T=t,
                                ratio=c["reduced"][i],
                                source=source,
                                mae=score(dist != 0),
                                connected_mae=score(dist > 0),
                                far_mae=score(far),
                                beyond12_mae=score(dist > 12),
                                ms=elapsed,
                            )
                        )
    table(out / ("controls.csv" if controls else "scale.csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=Path("artifacts/models"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--config", default="research")
    ap.add_argument("--reference", type=Path, default=Path("artifacts/reference"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/transfer"))
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = config(args.config)
    if not args.skip_train:
        train(cfg, args.data, args.models, args.steps, args.controls)
    evaluate(cfg, args.models, args.reference, args.out, args.controls)

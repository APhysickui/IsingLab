"""OOD evaluation. Source and disconnected vertices don't dominate distance scores."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .data import TC
from .graph import Graph
from .io import config, machine, store_npz, table, write_json
from .models import load_model, tensors
from .physics import bp
from .reference import name


@torch.inference_mode()
def forward_grid(model, g, T, source, depth=None):
    edges, k = tensors(g, 1.0)
    K = k / torch.tensor(T[:, None], dtype=k.dtype)
    x = torch.zeros((len(T), g.n))
    x[:, source] = 1
    pred = (model(edges, K, x, depth) * 0.5).tanh()
    pred[:, source] = 1
    return pred.numpy()


def evaluate(cfg, folder, models, out, tags, save_maps=False):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    c = cfg["transfer"]
    rows = []
    for seed in cfg["seeds"]:
        nets = {}
        for tag in tags:
            for kind in (
                ("plain", "neuralbp", "recurrent") if tag == "base" else ("neuralbp", "recurrent")
            ):
                path = models / f"{tag}_{kind}_{seed}.pt"
                nets[f"{tag}_{kind}"] = load_model(path)
        for L, d in c["sizes"]:
            for p in c["drop"]:
                fp = folder / name(L, d, p, seed)
                with np.load(fp) as z:
                    dist = z["dist"]
                    src = int(z["source"])
                    g = Graph(L**d, z["edges"])
                    temps = z["T"]
                    pair = z["pair"]
                    fk_sec = z["seconds"]
                    counts = z["counts"]
                if not np.allclose(temps, TC[d] * np.array(c["reduced"])):
                    raise ValueError("reference/config mismatch")
                if g.n != len(dist) or dist[src] != 0:
                    raise ValueError("inconsistent graph")
                obs = np.zeros(g.n)
                obs[src] = 1
                truth = pair.mean(axis=1)
                diameter = int(dist.max())
                steps = max(12, diameter * 2 + 4)
                keep = dist > 0
                all_targets = dist != 0
                far = dist >= max(4, int(np.ceil(0.5 * diameter)))
                beyond = dist > 12

                def row(method, pred, depth, ms, idx):
                    diff = np.abs(pred - truth[idx])

                    def avg(mask):
                        return float(np.mean(diff[mask])) if mask.any() else None

                    rows.append(
                        dict(
                            method=method,
                            L=L,
                            d=d,
                            N=g.n,
                            drop=p,
                            seed=seed,
                            T=temps[idx],
                            ratio=c["reduced"][idx],
                            source=src,
                            depth=depth,
                            max_dist=diameter,
                            reach=int(keep.sum()),
                            mae=avg(all_targets),
                            connected_mae=avg(keep),
                            far_mae=avg(far),
                            beyond12_mae=avg(beyond),
                            far_sites=int(far.sum()),
                            beyond12_sites=int(beyond.sum()),
                            far_truth=float(truth[idx, far].mean()) if far.any() else None,
                            ref_disagreement=float(abs(pair[idx, 0] - pair[idx, 1]).mean()),
                            fk_samples=int(counts[idx]),
                            fk_ms=fk_sec[idx] * 1000,
                            ms=ms,
                        )
                    )

                maps = {}
                if "base" in tags:
                    for label, limit, damp in [
                        ("BP12", 12, 0.0),
                        ("BP", max(128, steps * 2), 0.15),
                    ]:
                        preds = []
                        for i, T in enumerate(temps):
                            t = time.perf_counter()
                            y, it, err = bp(
                                g, T, obs, steps=limit, damping=damp, tol=1.0e-9, return_info=True
                            )
                            ms = (time.perf_counter() - t) * 1000
                            row(label, y, it, ms, i)
                            preds.append(y)
                        maps[label] = np.stack(preds)
                for key, model in nets.items():
                    choices = [("fixed", model.steps)]
                    if not key.endswith("plain"):
                        choices.append(("extended", steps))
                    for mode, n in choices:
                        tag = key + "_" + mode
                        t = time.perf_counter()
                        pred = forward_grid(model, g, temps, src, n)
                        ms = (time.perf_counter() - t) * 1000 / len(temps)
                        if not np.all(np.isfinite(pred)):
                            raise FloatingPointError((fp, tag))
                        maps[tag] = pred
                        for i, y in enumerate(pred):
                            row(tag, y, n, ms, i)
                if save_maps and seed == cfg["seeds"][0] and p in (0, 0.1, 0.2):
                    store_npz(
                        out / "maps" / fp.name,
                        dict(dist=dist, source=src, edges=g.edges, T=temps, truth=truth, **maps),
                    )
            print(seed, L, d, len(rows), round(time.perf_counter() - start, 1), flush=True)
        table(out / "transfer.csv", rows)
    write_json(
        out / "transfer_meta.json",
        dict(
            machine=machine(),
            settings=c,
            tags=tags,
            seeds=cfg["seeds"],
            time=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research")
    p.add_argument("--reference", type=Path, default=Path("artifacts/reference"))
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--out", type=Path, default=Path("artifacts/transfer"))
    p.add_argument("--tags", nargs="+", default=["base"])
    p.add_argument("--maps", action="store_true")
    a = p.parse_args()
    evaluate(config(a.config), a.reference, a.models, a.out, a.tags, a.maps)

"""Export the first, preselected seed and compact results for a fully offline lab."""

import argparse
import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np

from .graph import network
from .inverse import upper
from .io import ROOT, config
from .models import load_model
from .scaling import load_scale


def weights(model):
    return {key: value.cpu().numpy().tolist() for key, value in model.state_dict().items()}


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def means(path, key, measure, **filters):
    groups = {}
    for row in rows(path):
        if any(row[k] != str(v) for k, v in filters.items()):
            continue
        if row[measure]:
            groups.setdefault(row[key], []).append(float(row[measure]))
    return {name: round(float(np.mean(values)), 6) for name, values in groups.items()}


def payload(root=ROOT):
    artifacts = root / "artifacts"
    models = artifacts / "models"
    seed = 11
    scale = load_scale(models / f"scale_{seed}.pt")
    neural = load_model(models / f"base_neuralbp_{seed}.pt")
    cfg = config()
    settings = cfg["inverse"]
    g = network("karate")
    edges = np.stack(upper(g.n), axis=-1)
    true = np.flatnonzero(g.adjacency()[upper(g.n)]).tolist()
    layout = nx.spring_layout(nx.karate_club_graph(), seed=42, iterations=240, weight=None)
    xy = np.stack([layout[i] for i in range(g.n)])
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    runs = {}
    metric = {
        (r["method"], int(r["M"]), float(r["T"])): r
        for r in rows(artifacts / "blind/blind.csv")
        if int(r["seed"]) == seed
    }
    for i, t in enumerate(settings["temperatures"]):
        for m in settings["sizes"]:
            for key in ("prefix", "fixed"):
                with np.load(artifacts / f"blind/{key}_{i}_{m}.npz") as f:
                    v = metric[key, m, t]
                    runs[f"{i}_{m}_{key}"] = dict(
                        edges=np.flatnonzero(f["recovered"]).tolist(),
                        ap=round(float(v["ap"]), 4),
                        error=round(float(v["response_mae"]), 4),
                        best=np.argsort(-f["scores"])[:10].tolist(),
                    )
    curve = rows(artifacts / "phase.csv")
    therm = {}
    for L in cfg["phase"]["sizes"]:
        therm[str(L)] = [
            [float(t)]
            + [
                round(
                    float(
                        np.mean(
                            [
                                float(x[col])
                                for x in curve
                                if int(x["L"]) == L and float(x["T"]) == t
                            ]
                        )
                    ),
                    6,
                )
                for col in ("abs_m", "cv", "chi_abs", "binder")
            ]
            for t in cfg["phase"]["temperatures"]
        ]
    study = {}
    for key in ("transfer", "scale", "controls"):
        study.update(means(artifacts / f"confirm/{key}.csv", "method", "mae"))
    vote = {
        col: means(artifacts / "social/votes.csv", "method", col) for col in ("accuracy", "nll")
    }
    n_dim = {}
    for d in (2, 3, 4):
        n_dim[d] = means(artifacts / "transfer/transfer.csv", "method", "mae", d=d)
        n_dim[d].update(means(artifacts / "dimension/transfer.csv", "method", "mae", d=d))
    graph = np.load(artifacts / "social/vote_graph.npz")["Ising_L1"]
    vec = np.linalg.eigh(graph)[1][:, -1]
    order = np.argsort(vec)
    heat = graph[order][:, order].round(4)
    return dict(
        seed=seed,
        scale=weights(scale),
        nbp=weights(neural),
        karate=dict(
            true=true,
            all=edges.tolist(),
            xy=xy.round(5).tolist(),
            runs=runs,
            temps=settings["temperatures"],
            sizes=settings["sizes"],
        ),
        phase=therm,
        study=study,
        vote=vote,
        voteGraph=heat.tolist(),
        dimension=n_dim,
    )


def build(root=ROOT):
    directory = ROOT / "web"
    raw = json.dumps(payload(root), separators=(",", ":"), allow_nan=False)
    blob = "const ISING_DATA=" + raw + ";"
    if root.resolve() == ROOT:
        (directory / "results.js").write_text(blob, encoding="utf8")
    text = (directory / "index.html").read_text(encoding="utf8")
    text = text.replace(
        '<link rel="stylesheet" href="lab.css">',
        "<style>" + (directory / "lab.css").read_text(encoding="utf8") + "</style>",
    )
    for script in ("results", "engine", "field", "cover", "bridge", "lab"):
        # Use the selected run's payload even when the template lives elsewhere.
        js = (
            blob
            if script == "results"
            else (directory / (script + ".js")).read_text(encoding="utf8")
        )
        text = text.replace(f'<script src="{script}.js"></script>', "<script>" + js + "</script>")
    (root / "IsingLab.html").write_text(text, encoding="utf8")
    # Publish the same offline artifact on the /docs GitHub Pages branch source.
    (root / "docs").mkdir(exist_ok=True, parents=True)
    (root / "docs" / "index.html").write_text(text, encoding="utf8")
    (root / "docs" / ".nojekyll").touch()
    print("IsingLab.html", len(text.encode("utf-8")), "bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    build(p.parse_args().root)

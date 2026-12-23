"""Reproducible summaries. Replicates are seeds, not node-level predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .io import ROOT, table


def interval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {"n": len(x), "mean": float(np.mean(x)) if len(x) else None, "lo": None, "hi": None}
    mean = x.mean()
    half = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(n=len(x), mean=float(mean), lo=float(mean - half), hi=float(mean + half))


def by_seed(df, y):
    return df.groupby("seed")[y].mean().sort_index()


def paired(df, key, a, b, y):
    xx = by_seed(df[df[key] == a], y)
    yy = by_seed(df[df[key] == b], y)
    if len(xx) == 0 or not xx.index.equals(yy.index):
        raise ValueError("unpaired")
    return interval(xx - yy)


def transfer(artifacts, sub):
    frames = [
        pd.read_csv(artifacts / sub / name)
        for name in ("transfer.csv", "scale.csv", "controls.csv")
    ]
    if sub == "transfer":
        frames.append(pd.read_csv(artifacts / "dimension/transfer.csv"))
    return pd.concat(frames, ignore_index=True)


def vote_bootstrap(artifacts, roll_path):
    v = pd.read_csv(artifacts / "social/vote_rolls.csv")
    # Cluster all observations and mask repetitions that occurred on a single day.
    dates = pd.read_csv(roll_path).sort_values(["date", "rollnumber"]).date
    dates = dates.tail(v.roll.max() + 1).to_numpy()
    v["date"] = dates[v.roll]
    by = v.groupby(["method", "date"])[["total_loss", "n"]].sum().reset_index()
    a = by.pivot(index="date", columns="method", values="total_loss")
    den = by.pivot(index="date", columns="method", values="n")
    rng = np.random.default_rng(3211)
    boot = rng.integers(len(a), size=(20000, len(a)))
    rows = []
    for meth in a.columns:
        delta = (a["GNN_graph_PL"] - a[meth]).to_numpy()
        if not den["GNN_graph_PL"].equals(den[meth]):
            raise ValueError("mismatched date denominators")
        counts = den[meth].to_numpy()
        sims = delta[boot].sum(1) / counts[boot].sum(1)
        lo, hi = np.quantile(sims, [0.025, 0.975])
        rows.append(
            dict(baseline=meth, n_days=len(a), delta_nll=delta.sum() / counts.sum(), lo=lo, hi=hi)
        )
    return rows


def analyze(artifacts=ROOT / "artifacts", data=ROOT / "data"):
    out = artifacts / "statistics"
    out.mkdir(exist_ok=True, parents=True)
    effects = []
    means = []

    def summarize(df, label, metric):
        for name, group in df.groupby("method"):
            means.append(
                dict(study=label, metric=metric, method=name, **interval(by_seed(group, metric)))
            )

    def contrast(df, label, metric, a, b):
        effects.append(
            dict(study=label, metric=metric, A=a, B=b, **paired(df, "method", a, b, metric))
        )

    for section in ("confirm", "transfer"):
        frame = transfer(artifacts, section)
        for d, group in frame.groupby("d"):
            label = section + str(d)
            for metric in ("mae", "far_mae"):
                summarize(group, label, metric)
            if d == 2:
                for base in ("degree", "scale_global", "base_plain_fixed", "prior", "distance"):
                    contrast(group, label, "mae", "scale", base)
            if section == "transfer":
                contrast(group, label, "mae", "tuned_recurrent_fixed", "base_recurrent_fixed")
                contrast(group, label, "mae", "tuned_recurrent_extended", "base_recurrent_extended")
            if section == "confirm":
                for subset, group2 in [
                    ("large", group[group.L > 12]),
                    ("small", group[group.L <= 12]),
                ]:
                    summarize(group2, "confirm_" + subset, "mae")
                    contrast(group2, "confirm_" + subset, "mae", "scale", "degree")
    inv = pd.read_csv(artifacts / "inverse/inverse.csv")
    for M, group in inv.groupby("M"):
        label = f"inverse_{M}"
        summarize(group, label, "ap")
        for m in ("L1_PL", "pair_mlp", "ridge_mf"):
            contrast(group, label, "ap", "GNN", m)
    blind = pd.read_csv(artifacts / "blind/blind.csv")
    for label, grp in [
        ("all", blind),
        ("T4", blind.query("T==4 and M==1000")),
        ("cold", blind.query("T==0.8 and M==1000")),
    ]:
        for metric in ["f1", "response_mae", "estimated"]:
            summarize(grp, "blind_" + label, metric)
            contrast(grp, "blind_" + label, metric, "prefix", "fixed")
    for split in ["benchmark", "long", "critical"]:
        q = pd.read_csv(artifacts / split / "benchmark.csv")
        q["method"] = q.method + "_" + q.block.astype(str)
        for metric in (
            "ess_s_e",
            "ess_s_absm",
            "rhat_e",
            "rhat_absm",
            "rhat_m",
            "e_err",
            "absm_err",
        ):
            summarize(q, split, metric)
    bridge = pd.read_csv(artifacts / "bridge/bridges.csv")
    for y in ("mae", "remote_mae"):
        summarize(bridge, "bridge", y)
        contrast(bridge, "bridge", y, "composed", "direct_scale")
    costs = pd.read_csv(artifacts / "latency_repeat/latency.csv")
    costs["method"] = costs.method + "_" + costs.samples.astype(str)
    summarize(costs, "latency", "mae")
    contrast(costs, "latency", "mae", "scale_0", "FK_128")
    table(out / "means.csv", means)
    table(out / "contrasts.csv", effects)
    vote = vote_bootstrap(artifacts, data / "S117_rollcalls.csv")
    table(out / "vote_by_day.csv", vote)
    # Peak temperatures are the grid maximizers, ties handled as a small plateau.
    coupled = pd.read_csv(artifacts / "coupled/coupled.csv")
    peaks = []
    for group, z in coupled.groupby("family"):
        line = z.groupby("T").mean(numeric_only=True)
        for key in ("tau_met", "tau_wolff", "chi", "edge_ap", "far_mean"):
            best = line[key].max()
            maxima = line.index[line[key] >= best - 1.0e-10]
            plateau = line.index[line[key] >= best - 0.01] if key == "edge_ap" else maxima
            peaks.append(
                dict(
                    family=group,
                    quantity=key,
                    first_max=min(maxima),
                    value=best,
                    lower=min(plateau),
                    upper=max(plateau),
                )
            )
    table(out / "peaks.csv", peaks)
    diag = []
    for sub in ("reference", "confirm_ref"):
        files = list((artifacts / sub).glob("*.npz"))
        with_maps = [{} for _ in files]
        for i, path in enumerate(files):
            with np.load(path) as z:
                for field in ("counts", "first_difference", "diff"):
                    with_maps[i][field] = z[field].tolist()
        arrays = {k: np.concatenate([a[k] for a in with_maps]) for k in with_maps[0]}
        diag.append(
            dict(
                set=sub,
                maps=len(arrays["diff"]),
                graphs=len(files),
                extended=int((arrays["counts"] > arrays["counts"].min()).sum()),
                initial_max=max(arrays["first_difference"]),
                initial_mean=arrays["first_difference"].mean(),
                final_max=max(arrays["diff"]),
                final_mean=arrays["diff"].mean(),
            )
        )
    table(out / "mc_checks.csv", diag)
    time_rows = []
    for group in ("base", "tuned", "mixed"):
        data_files = list((artifacts / "models").glob(group + "_*.json"))
        for path in data_files:
            row = json.loads(path.read_text())
            time_rows.append(
                dict(
                    model=path.stem,
                    seconds=row["seconds"],
                    parameters=row["parameters"],
                    MB=row["peak_memory"] / 2**20 if row["peak_memory"] else None,
                )
            )
    if time_rows:
        table(out / "training.csv", sorted(time_rows, key=lambda x: x["model"]))
    print(
        "Wrote",
        len(means),
        "means",
        len(effects),
        "contrasts and",
        len(vote),
        "vote comparisons",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    analyze(args.artifacts, args.data)

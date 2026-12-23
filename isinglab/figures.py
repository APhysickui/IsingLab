"""Figures for the paper. Matplotlib uses only the checked-in measurement tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .io import ROOT
from .physics import TC2
from .statistics import transfer

BLUE = "#0F4D92"
AQUA = "#087D79"
RED = "#B64342"
GOLD = "#B77A22"
GREY = "#677882"
INK = "#1D3038"
LIGHT = "#DFE6E7"
PURPLE = "#735594"
COLORS = [BLUE, AQUA, RED, GOLD, PURPLE, GREY]
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 13.5,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 14,
        "axes.linewidth": 1.35,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "legend.fontsize": 11.5,
        "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "mathtext.fontset": "dejavusans",
    }
)
CMAP = LinearSegmentedColormap.from_list(
    "pin", ["#1A4053", "#448C94", "#b8d4b1", "#FFE289", "#F28C4B", "#BD3E2A"]
)


def panel(ax, name):
    ax.set_title(name, loc="left", pad=10)
    ax.set_axisbelow(True)
    ax.tick_params(length=4, width=1.2)
    ax.grid(axis="y", color=LIGHT, lw=0.8)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(name, flush=True)


def ribbon(ax, data, x, y, color, label, marker="o", warn=False):
    agg = data.groupby(x)[y].agg(["mean", "std", "count"]).sort_index()
    q = 2.776 * agg["std"].fillna(0).values / np.sqrt(agg["count"].values)
    xx = agg.index.to_numpy()
    mu = agg["mean"].values
    ax.fill_between(xx, mu - q, mu + q, color=color, alpha=0.11, lw=0)
    ax.plot(xx, mu, lw=2.2, color=color, marker=marker, ms=4.8, mec="white", mew=0.6, label=label)


def phase(a, out):
    x = pd.read_csv(a / "phase.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.95))
    for ax, col, tag, yl in zip(
        axs,
        ["abs_m", "cv", "binder"],
        ["a   Magnetization", "b   Specific heat", "c   Binder crossing"],
        ["Mean |m|", "Heat capacity / spin", "Binder cumulant"],
    ):
        panel(ax, tag)
        ax.axvline(TC2, color=GREY, ls="--", lw=1.1)
        for L, color, m in zip([8, 16, 32], COLORS, "os^"):
            ribbon(ax, x[x.L == L], "T", col, color, "L = " + str(L), m)
        ax.set(xlabel="Temperature T", ylabel=yl)
        if col == "binder":
            ax.set(xlim=(2.195, 2.345), ylim=(0.46, 0.675), xticks=[2.2, 2.24, 2.28, 2.32])
        else:
            ax.set_xlim(1.47, 4.04)
    axs[0].legend(loc="upper right", handlelength=1.6)
    save(fig, out, "01_phase")


def maps(a, out):
    L = 32
    with np.load(a / "transfer/maps/d2_L32_p10_s11.npz") as z:
        source = int(z["source"])
        truth = z["truth"][1]
        plain = z["base_plain_fixed"][1]
        t = z["T"][1]
        dist = z["dist"]
        edges = z["edges"]
    from .scaling import load_scale, predict_scale

    snet = load_scale(a / "models/scale_11.pt")
    y = predict_scale(snet, edges, t, dist, source)[0]
    center = np.array([L // 2, L // 2]) - np.unravel_index(source, (L, L))
    fig, axs = plt.subplots(1, 4, figsize=(12.3, 3.6))
    for ax, field, lab in zip(
        axs,
        [truth, plain, y, abs(y - truth)],
        ["a  FK reference", "b  12-layer GNN", "c  Scale + GNN", "d  Absolute error"],
    ):
        ax.set_title(lab, loc="left", pad=9)
        z = np.roll(field.reshape(L, L), center, (0, 1))
        high = 0.4 if ax is axs[-1] else 1
        im = ax.imshow(
            z, vmin=0, vmax=high, cmap="magma" if high < 1 else CMAP, interpolation="nearest"
        )
        if high == 1:
            ax.scatter([16], [16], s=75, marker="*", color="white", edgecolors=INK, zorder=3)
        ax.set_axis_off()
        cb = fig.colorbar(
            im, ax=ax, location="bottom", aspect=24, pad=0.03, ticks=[0, high / 2, high]
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, pad=2)
    save(fig, out, "02_maps")


def generalization(a, out):
    x = transfer(a, "confirm")
    fig, (left, r) = plt.subplots(
        1, 2, figsize=(11.9, 4.3), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    panel(left, "a   Unseen bond dilution")
    palette = [
        ("base_plain_fixed", "Plain 12-layer GNN", GREY),
        ("distance", "Distance + GNN", GOLD),
        ("degree", "Scaling + degrees", AQUA),
        ("scale", "Scaling + GNN", BLUE),
    ]
    for (kind, title, color), marker in zip(palette, "oD^s"):
        u = x[x.method == kind].groupby(["seed", "L"]).mae.mean().reset_index()
        ribbon(left, u, "L", "mae", color, title, marker)
    left.set(
        xlabel="Lattice side L", ylabel="Response MAE", xticks=[8, 12, 20, 40, 56], ylim=(0, 0.225)
    )
    left.axvline(14, ls=":", color=GREY)
    left.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.0),
        columnspacing=0.9,
        handlelength=1.6,
        fontsize=10,
    )
    panel(r, "b   Accuracy vs. query cost")
    lat = pd.read_csv(a / "latency_repeat/latency.csv")
    s = lat[lat.method == "FK"].groupby("samples").agg({"ms": "median", "mae": "mean"})
    r.plot(s.ms, s.mae, "o-", color=AQUA, label="FK", lw=2.1, ms=6)
    for k, item in s.iterrows():
        r.annotate(
            str(k),
            (item.ms, item.mae),
            xytext=(5, 3),
            textcoords="offset points",
            color=AQUA,
            fontsize=11,
        )
    bl = lat[lat.method == "scale"]
    r.scatter(bl.ms.median(), bl.mae.mean(), marker="*", s=160, color=RED)
    r.annotate(
        "Scale + GNN",
        (bl.ms.median(), bl.mae.mean()),
        xytext=(-8, 17),
        textcoords="offset points",
        fontsize=12,
        color=RED,
    )
    r.set(
        xlabel="Median CPU latency (ms, log scale)",
        ylabel="Response MAE",
        xscale="log",
        ylim=(0, 0.045),
        xlim=(1.45, 51),
    )
    r.set_xticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
    r.legend(loc="upper right", handlelength=1.3)
    save(fig, out, "03_transfer")


def highdim(a, out):
    x = pd.read_csv(a / "highdim/curves.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.0))
    for ax, d, limits, ref in [(axs[0], 3, (4.32, 4.69), 4.512), (axs[1], 4, (6.48, 6.91), 6.68)]:
        panel(ax, ("a" if d == 3 else "b") + "   " + str(d) + "D periodic lattice")
        ax.axvline(ref, color=GREY, lw=1.1, ls="--")
        for (L, g), color, marker in zip(x[x.d == d].groupby("L"), COLORS, "o^sD"):
            ribbon(ax, g, "T", "binder", color, "L = " + str(L), marker)
        ax.set(xlabel="Temperature T", ylabel="Binder cumulant", xlim=limits, ylim=(-0.01, 0.70))
        if d == 3:
            ax.set_xticks([4.35, 4.45, 4.55, 4.65])
        ax.legend(ncol=2, loc="lower left", columnspacing=0.9, handlelength=1.4, fontsize=10.5)
    ax = axs[-1]
    panel(ax, "c   Recurrence across dimensions")
    df = transfer(a, "transfer")
    for i, (method, label, color) in enumerate(
        [
            ("base_recurrent_fixed", "12 steps", GREY),
            ("base_recurrent_extended", "Extended", BLUE),
            ("tuned_recurrent_extended", "Tuned + extended", AQUA),
        ]
    ):
        y = (
            df[df.method == method]
            .groupby(["d", "seed"])
            .mae.mean()
            .groupby("d")
            .agg(["mean", "sem"])
        )
        ax.bar(
            np.arange(3) + (i - 1) * 0.255,
            y["mean"],
            width=0.23,
            color=color,
            label=label,
            yerr=y["sem"] * 2.776,
            error_kw={"elinewidth": 1.2, "capsize": 2.1, "ecolor": INK},
        )
    ax.set(xticks=[0, 1, 2], xticklabels=["2D", "3D", "4D"], ylabel="Response MAE", ylim=(0, 0.28))
    ax.legend(loc="upper right", fontsize=10.5, handlelength=1)
    save(fig, out, "04_dimension")


def benchmark(a, out):
    x = pd.read_csv(a / "critical/benchmark.csv")
    fig, (left, r) = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={"width_ratios": [1, 1.2]})
    panel(left, "a   Proposal acceptance")
    for method, col, label, marker in [
        ("parallel_MH", BLUE, "Factorized", "o"),
        ("ar_MH", RED, "Autoregressive", "s"),
    ]:
        ribbon(left, x[x.method == method], "block", "accept", col, label, marker)
    left.set(
        xlabel="Proposed sites per block",
        ylabel="Fraction accepted",
        xticks=[4, 8, 16, 32],
        ylim=(0, 1.04),
    )
    left.legend(loc="lower left")
    panel(r, "b   Effective energy samples per second")
    q = x[(x.block == 0) | (x.block == 4)]
    tags = ["wolff", "checkerboard", "heatbath", "metropolis", "parallel_MH", "ar_MH"][::-1]
    labels = ["Wolff", "Checkerboard", "Heat bath", "Metropolis", "Factorized (4)", "AR (4)"][::-1]
    for i, method in enumerate(tags):
        v = q[q.method == method].ess_s_e
        col = [RED, BLUE, GREY, GREY, AQUA, AQUA][i]
        r.hlines(i, 1000, v.median(), color=col, lw=10)
        r.scatter(v, [i] * len(v), s=14, facecolors="white", edgecolors=col, linewidths=1, zorder=3)
        r.text(v.max() * 1.1, i, f"{v.median():,.0f}", color=col, va="center", fontsize=11)
    r.set(
        yticks=np.arange(6),
        yticklabels=labels,
        xscale="log",
        xlabel="ESS/s (log scale)",
        xlim=(1000, 490000),
        ylim=(-0.6, 5.6),
    )
    r.grid(False, axis="y")
    r.grid(axis="x", lw=0.8, color=LIGHT)
    save(fig, out, "05_sampling")


def inverse(a, out):
    q = pd.read_csv(a / "inverse/inverse.csv")
    fig, (left, r) = plt.subplots(1, 2, figsize=(11.8, 4.35))
    panel(left, "a   Sample budget")
    for (key, title, col), marker in zip(
        [
            ("GNN", "Pair GNN", BLUE),
            ("L1_PL", "L1 PL", RED),
            ("ridge_mf", "Ridge MF", AQUA),
            ("correlation", "Correlation", GREY),
        ],
        "osD^",
    ):
        group = q[q.method == key].groupby(["seed", "M"]).ap.mean().reset_index()
        ribbon(left, group, "M", "ap", col, title, marker)
    left.set(
        xscale="log",
        xlabel="Equilibrium snapshots M",
        ylabel="Average precision",
        ylim=(0.18, 0.96),
    )
    left.set_xticks([50, 200, 1000, 5000], ["50", "200", "1,000", "5,000"])
    left.legend(ncol=2, loc="lower right", fontsize=11, handlelength=1.4, columnspacing=1.0)
    panel(r, "b   Temperature dependence")
    for M, col, marker in zip([50, 200, 1000, 5000], [GREY, GOLD, BLUE, AQUA], "^Dso"):
        group = q.query("M==@M and method=='GNN'").groupby(["seed", "T"]).ap.mean().reset_index()
        ribbon(r, group, "T", "ap", col, f"M = {M:,}", marker)
    r.set(
        xlabel="Temperature T",
        ylabel="Pair GNN average precision",
        ylim=(0, 1.07),
        xlim=(0.55, 10.1),
    )
    r.legend(loc="lower center", ncol=2, handlelength=1.3, columnspacing=1.0, fontsize=10.5)
    save(fig, out, "06_inverse")


def karate(a, out):
    q = pd.read_csv(a / "blind/blind.csv")
    q = q[q.M == 1000]
    fig, axs = plt.subplots(1, 3, figsize=(12.3, 4.1))
    for ax, key, letter, name, ylabel in [
        (axs[0], "f1", "a", "Edge recovery", "F1"),
        (axs[1], "response_mae", "b", "Held-out response", "MAE at T = 3.5"),
    ]:
        panel(ax, letter + "   " + name)
        for method, title, col, m in [
            ("fixed", "Threshold 0.5", GREY, "o"),
            ("prefix", "Holdout", BLUE, "s"),
        ]:
            ribbon(ax, q[q.method == method], "T", key, col, title, m)
        ax.set(
            xlabel="Snapshot temperature T",
            ylabel=ylabel,
            xlim=(0.6, 10.2),
            xticks=[1, 2, 4, 6, 8, 10],
        )
    axs[0].legend(loc="lower right", fontsize=10.5, handlelength=1.4)
    from .publish import payload

    graph = payload(a.parent)["karate"]
    ax = axs[2]
    ax.set_title("c   Karate graph at T = 4", loc="left", pad=10)
    xy = np.array(graph["xy"])
    truth = set(graph["true"])
    pred = set(graph["runs"]["5_1000_prefix"]["edges"])
    for k in sorted(truth | pred):
        i, j = graph["all"][k]
        color = AQUA if k in truth & pred else (RED if k in pred else GOLD)
        ax.plot(
            *xy[[i, j]].T,
            color=color,
            alpha=0.75,
            lw=1.5 if color != AQUA else 1.1,
            ls="--" if color == GOLD else "-",
            zorder=1,
        )
    ax.scatter(*xy.T, s=34, color=INK, edgecolors="white", zorder=2, lw=0.6)
    ax.invert_yaxis()
    ax.set_axis_off()
    ax.legend(
        handles=[
            Line2D([0], [0], color=c, ls=style, lw=2, label=name)
            for c, name, style in [(AQUA, "Hit", "-"), (RED, "Extra", "-"), (GOLD, "Miss", "--")]
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        handlelength=1.1,
        columnspacing=0.6,
        fontsize=11,
    )
    save(fig, out, "07_karate")


def coupled(a, out):
    df = pd.read_csv(a / "coupled/coupled.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 4.25))
    for ax, name, title in zip(
        axs, ["grid", "sbm", "karate"], ["a   Diluted grid", "b   Communities", "c   Karate club"]
    ):
        panel(ax, title)
        q = df[df.family == name].groupby("T").mean(numeric_only=True)
        for key, tag, color, style in [
            ("chi", "Fluctuation", BLUE, "-"),
            ("tau_met", "MC time", RED, "--"),
            ("edge_ap", "Edge AP", AQUA, "-"),
            ("far_mean", "Far correlation", GREY, ":"),
        ]:
            y = q[key] / q[key].max() if key in ("chi", "tau_met") else q[key]
            ax.plot(
                q.index,
                y,
                style,
                color=color,
                lw=2.0,
                marker="." if key == "edge_ap" else None,
                label=tag,
            )
        ax.set(xlabel="Temperature T", ylim=(-0.04, 1.07), xlim=(0.75, 10.1))
    axs[0].set_ylabel("Scaled values")
    axs[1].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4, fontsize=11.5, columnspacing=1.35
    )
    save(fig, out, "08_coupled")


def bridges(a, out):
    z = np.load(a / "bridge/pair_16_2.000_0.25.npz")
    fig = plt.figure(figsize=(11.8, 4.2))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.65])
    top = fig.add_subplot(grid[0, :2])
    bottom = fig.add_subplot(grid[1, :2])
    for ax, key, lab in (
        (top, "direct_scale", "a  Whole graph"),
        (bottom, "composed", "b  Split at bridge"),
    ):
        for side in range(2):
            # A 16x16 field next to B, centering the two ends of the bridge.
            data = z[key].reshape(2, 16, 16)[side]
            mat = np.roll(data, (8, 15 if side == 0 else 0), axis=(0, 1))
            x = side * 25
            ax.imshow(
                mat, cmap=CMAP, vmin=0, vmax=1, extent=[x, x + 16, 0, 16], interpolation="nearest"
            )
        ax.plot([15.5, 25.5], [7.5, 7.5], color=INK, lw=1.8, marker="o", ms=4)
        ax.text(20.5, 10, r"$J_b=0.25$", size=11, ha="center")
        ax.text(-2.5, 8, lab, ha="right", va="center", fontsize=13, fontweight="bold")
        ax.set_xlim(-21, 41)
        ax.set_axis_off()
    r = fig.add_subplot(grid[:, 2])
    panel(r, "c   Remote response error")
    q = pd.read_csv(a / "bridge/bridges.csv")
    for method, label, color, m in [
        ("direct_scale", "Whole graph", GREY, "o"),
        ("neuralbp", "Neural BP", RED, "^"),
        ("composed", "Split at bridge", BLUE, "s"),
    ]:
        data = q[q.method == method].groupby(["seed", "J"]).remote_mae.mean().reset_index()
        ribbon(r, data, "J", "remote_mae", color, label, m)
    r.set(
        xlabel="Bridge strength",
        ylabel="MAE (log scale)",
        xticks=[0.25, 1.0, 2.0],
        yscale="log",
        ylim=(0.0008, 1.0),
    )
    r.legend(loc="center", ncol=1, fontsize=11, handlelength=1.5)
    save(fig, out, "10_bridge")


def voting(a, out):
    q = pd.read_csv(a / "statistics/vote_by_day.csv").set_index("baseline")
    mat = np.load(a / "social/vote_graph.npz")["Ising_L1"]
    vec = np.linalg.eigh(mat)[1][:, -1]
    idx = np.argsort(vec)
    fig, (left, r) = plt.subplots(
        1, 2, figsize=(11.8, 4.1), gridspec_kw={"width_ratios": [1, 1.35]}
    )
    left.set_title("a   Fitted voting interactions", loc="left", pad=10)
    im = left.imshow(
        mat[idx][:, idx], cmap="RdBu_r", vmin=-0.125, vmax=0.125, interpolation="nearest"
    )
    left.set(
        xlabel="Members (spectral order)",
        ylabel="Members",
        xticks=[0, 49, 98],
        xticklabels=[1, 50, 99],
        yticks=[0, 49, 98],
        yticklabels=[1, 50, 99],
    )
    cb = fig.colorbar(im, ax=left, shrink=0.8, ticks=[-0.12, 0, 0.12])
    cb.outline.set_visible(False)
    panel(r, "b   Masked votes: paired log loss")
    names = [
        "random_graph_PL",
        "corr_graph_PL",
        "Ising_L1",
        "full_ridge_PL",
        "low_rank",
        "logistic",
    ]
    labels = [
        "Random edges",
        "Correlation edges",
        "Sparse Ising",
        "Full ridge Ising",
        "Low rank",
        "Logistic",
    ]
    r.axvline(0, color=GREY, ls="--", lw=1.35)
    for i, key in enumerate(names):
        row = q.loc[key]
        color = BLUE if row.hi < 0 else GREY
        r.hlines(i, row.lo, row.hi, color=color, lw=2)
        r.scatter(row.delta_nll, i, s=42, color=color, zorder=3)
    r.set(
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        xlabel="GNN graph minus comparator (nats)",
        ylim=(-0.65, len(labels) - 0.35),
        xlim=(-0.027, 0.0065),
        xticks=[-0.025, -0.015, -0.005, 0.005],
    )
    save(fig, out, "09_votes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    ap.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = ap.parse_args()
    for figure in [
        phase,
        maps,
        generalization,
        highdim,
        benchmark,
        inverse,
        karate,
        coupled,
        voting,
        bridges,
    ]:
        figure(args.artifacts, args.out)


if __name__ == "__main__":
    main()

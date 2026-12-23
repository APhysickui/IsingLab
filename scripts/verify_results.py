"""Cross-check the shipped run or a complete independent lab run. No training."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

TABLES = {
    "phase.csv": (300, ["L", "T", "seed"], ["binder", "e", "ess_e", "ess_abs"]),
    "highdim/curves.csv": (640, ["d", "L", "T", "seed"], ["binder", "e", "ess_energy", "ess_absm"]),
    "transfer/transfer.csv": (
        11025,
        ["method", "L", "d", "T", "drop", "seed"],
        ["mae", "ref_disagreement"],
    ),
    "dimension/transfer.csv": (12600, ["method", "L", "d", "T", "drop", "seed"], ["mae"]),
    "transfer/scale.csv": (1400, ["method", "L", "d", "T", "drop", "seed"], ["mae"]),
    "transfer/controls.csv": (2100, ["method", "L", "d", "T", "drop", "seed"], ["mae"]),
    "confirm/transfer.csv": (2625, ["method", "L", "d", "T", "drop", "seed"], ["mae"]),
    "confirm/scale.csv": (750, ["method", "L", "d", "T", "drop", "seed"], ["mae"]),
    "confirm/controls.csv": (1125, ["method", "L", "d", "T", "drop", "seed"], ["mae"]),
    "latency/latency.csv": (1575, ["method", "L", "T", "drop", "seed", "samples"], ["mae", "ms"]),
    "latency_repeat/latency.csv": (
        1575,
        ["method", "L", "T", "drop", "seed", "samples"],
        ["mae", "ms"],
    ),
    "benchmark/benchmark.csv": (
        330,
        ["L", "T", "seed", "method", "block"],
        ["ess_s_e", "rhat_e", "rhat_absm"],
    ),
    "long/benchmark.csv": (
        180,
        ["L", "T", "seed", "method", "block"],
        ["ess_s_e", "rhat_e", "rhat_absm"],
    ),
    "critical/benchmark.csv": (
        60,
        ["L", "T", "seed", "method", "block"],
        ["ess_s_e", "rhat_e", "rhat_absm"],
    ),
    "inverse/inverse.csv": (4800, ["seed", "family", "T", "method", "M"], ["ap", "K_rmse"]),
    "size_transfer/size_transfer.csv": (
        1000,
        ["seed", "kind", "N", "method", "M"],
        ["ap", "K_rmse"],
    ),
    "closure/recovery.csv": (640, ["seed", "T", "method", "M"], ["f1", "response_mae", "ap"]),
    "blind/blind.csv": (320, ["seed", "T", "method", "M"], ["f1", "response_mae", "ap"]),
    "signed/signed.csv": (675, ["seed", "T", "method", "kind", "task"], ["error"]),
    "bridge/bridges.csv": (540, ["seed", "T", "method", "L", "J"], ["mae", "remote_mae"]),
    "coupled/coupled.csv": (
        600,
        ["seed", "T", "family"],
        ["far_mean", "chi", "edge_ap", "tau_met"],
    ),
    "social/votes.csv": (45, ["method", "seed"], ["nll", "accuracy", "brier"]),
    "social/vote_rolls.csv": (6570, ["method", "seed", "roll"], ["total_loss", "n"]),
}


def verify(base):
    art = base / "artifacts"

    def read(path):
        return json.loads((art / path).read_text())

    checks = {}
    for path, (number, unique, finite) in TABLES.items():
        z = pd.read_csv(art / path)
        if len(z) != number or z.duplicated(unique).any():
            raise AssertionError(path)
        if not np.isfinite(z[finite].values).all():
            raise AssertionError(f"Non-finite in {path}")
        for metric in ("ap", "f1", "accuracy", "brier", "accept"):
            if metric in z and not z[metric].dropna().between(0, 1).all():
                raise AssertionError((path, metric))
        checks[path] = len(z)
    for folder, ngraph in (("reference", 225), ("confirm_ref", 75)):
        files = list((art / folder).glob("*.npz"))
        assert len(files) == ngraph
        for f in files:
            with np.load(f) as z:
                estimates = z["pair"]
                if not (estimates[:, :, int(z["source"])] == 1).all():
                    raise AssertionError(f)
                assert np.all((estimates >= 0) & (estimates <= 1))
                assert np.all(estimates[:, :, z["dist"] < 0] == 0)
                assert np.allclose(abs(estimates[:, 0] - estimates[:, 1]).mean(1), z["diff"])
                assert (
                    z["counts"]
                    == np.where(z["first_difference"] > 0.02, z["n_samples"] * 8, z["n_samples"])
                ).all()
    for path, sha in read("social/votes.json")["sha256"].items():
        if hashlib.sha256((base / "data" / path).read_bytes()).hexdigest() != sha:
            raise AssertionError(f"Vote source changed: {path}")
    weights = list((art / "models").glob("*.pt"))
    assert len(weights) == 65
    for f in weights:
        payload = torch.load(f, map_location="cpu", weights_only=True)
        assert payload["seed"] in (11, 23, 37, 51, 79)
        assert all(torch.isfinite(t).all() for t in payload["state"].values())
        curve = pd.read_csv(f.with_suffix(".csv"))
        assert curve["step"].is_monotonic_increasing
        assert payload["step"] in curve.step.values
    html = (base / "IsingLab.html").read_text(encoding="utf-8")
    if re.search(r"<script\s+src=|<link[^>]*stylesheet", html):
        raise AssertionError("non-inline lab")
    for chunk in ["const ISING_DATA", "class SpinWorld", "function drawBridge", "function archive"]:
        assert chunk in html, chunk
    payload = json.loads(html.split("const ISING_DATA=", 1)[1].split(";</script>", 1)[0])
    for row in pd.read_csv(art / "blind/blind.csv").query("seed==11").itertuples(index=False):
        tid = payload["karate"]["temps"].index(row.T)
        visible = payload["karate"]["runs"][f"{tid}_{row.M}_{row.method}"]
        assert abs(visible["error"] - row.response_mae) <= 0.00005001
        assert len(visible["edges"]) == row.estimated
    for name, spec in [("nbp", "base_neuralbp_11"), ("scale", "scale_11")]:
        state = torch.load(art / "models" / (spec + ".pt"), map_location="cpu", weights_only=True)[
            "state"
        ]
        for key, value in state.items():
            np.testing.assert_array_equal(payload[name][key], value.numpy())
    for ext in ("png", "pdf"):
        assert len(list((base / "figures").glob("*." + ext))) == 10
    result = dict(
        tables=checks, rows=sum(checks.values()), weights=len(weights), reference_graphs=300
    )
    if base == ROOT:
        parity = read("browser_parity.json")
        assert len(parity) >= 16 and max(z["max_error"] for z in parity) < 2e-5
        assert len(read("colab_check.json")["rows"]) == 5
        assert (base / "output/pdf/IsingLab.pdf").read_bytes().startswith(b"%PDF-")
        for nb in (base / "notebooks").glob("*.ipynb"):
            for cell in json.loads(nb.read_text())["cells"]:
                if cell["cell_type"] == "code":
                    assert cell["execution_count"] is not None
                    assert all(o["output_type"] != "error" for o in cell["outputs"])
        for md in [base / "README.md", *list((base / "docs").glob("*.md"))]:
            for path in re.findall(r"\]\(([^)]+)\)", md.read_text()):
                if path.startswith(("https://", "http://", "#")):
                    continue
                if not (md.parent / path).exists():
                    raise FileNotFoundError((md, path))
        result.update(
            browser_maps=len(parity), peak_browser_error=max(z["max_error"] for z in parity)
        )
    return result


def compare(replica):
    """Compare matched estimands. Timing, ESS/s and wall-clock fields cannot be expected to agree."""
    orig = ROOT / "artifacts"
    replay = replica / "artifacts"
    comparisons = []
    for key, (n, by, metrics) in TABLES.items():
        x = pd.read_csv(orig / key).sort_values(by).reset_index(drop=True)
        y = pd.read_csv(replay / key).sort_values(by).reset_index(drop=True)
        pd.testing.assert_frame_equal(x[by], y[by], check_dtype=False)
        for metric in metrics:
            if metric in ("ms", "ess_s_e"):
                continue
            delta = (x[metric] - y[metric]).abs()
            comparisons.append(
                dict(
                    table=key,
                    column=metric,
                    n=n,
                    original=x[metric].mean(),
                    repeat=y[metric].mean(),
                    max_abs_diff=delta.max(),
                    mean_abs_diff=delta.mean(),
                )
            )
    results = pd.DataFrame(comparisons)
    out = orig / "statistics/cpu_replay.csv"
    results.to_csv(out, index=False)
    clocks = []
    for base, platform in ((orig, "study"), (replay, "cpu_replay")):
        v = pd.read_csv(base / "latency_repeat/latency.csv")
        for (method, k), group in v.groupby(["method", "samples"]):
            clocks.append(
                dict(
                    platform=platform,
                    method=method,
                    M=k,
                    n=len(group),
                    median_ms=group.ms.median(),
                    mean_mae=group.mae.mean(),
                )
            )
    pd.DataFrame(clocks).to_csv(orig / "statistics/repeated_latency.csv", index=False)
    print(results.nlargest(5, "max_abs_diff").to_string(index=False))
    return len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=Path, help="the root of a new research-profile run")
    parser.add_argument(
        "--write", action="store_true", help="write audit results to artifacts/audit.json"
    )
    args = parser.parse_args()
    r = verify(ROOT)
    if args.compare:
        r["repeat"] = verify(args.compare.resolve())
        r["paired_columns"] = compare(args.compare.resolve())
    if args.write:
        (ROOT / "artifacts/audit.json").write_text(json.dumps(r, indent=2))
    print("OK", len(r["tables"]), "tables", r["rows"], "rows", r["weights"], "models")

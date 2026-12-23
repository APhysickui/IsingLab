"""Verify browser-side predictions against independently evaluated PyTorch models."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isinglab import Graph, bp, exact, lattice
from isinglab.exchange import read_capture, replay
from isinglab.io import write_json
from isinglab.models import load_model, predict
from isinglab.scaling import load_scale, predict_scale

torch.set_num_threads(1)
cases = ROOT / "artifacts/tmp/ui/browser_cases.json"
raw = json.loads(cases.read_text())
model = load_model(ROOT / "artifacts/models/base_neuralbp_11.pt")
scale = load_scale(ROOT / "artifacts/models/scale_11.pt")
checks = []
for row in raw:
    g = Graph(row["L"] ** row["d"], row["edges"])
    obs = np.zeros(g.n)
    obs[row["src"]] = 1
    pred = {
        "bp": bp(g, row["T"], obs, steps=64, damping=0, tol=0),
        "nbp": predict(model, g, row["T"], obs),
    }
    if row["d"] == 2:
        pred["scalar"] = predict_scale(
            scale, g.edges, row["T"], g.distances(row["src"]), row["src"]
        )[0]
    for key, values in pred.items():
        err = float(np.max(abs(values - row[key])))
        checks.append(dict(d=row["d"], L=row["L"], T=row["T"], method=key, max_error=err))
        if err > 2.0e-5:
            raise AssertionError(checks[-1])
js_exact = json.loads((cases.parent / "exact_four.json").read_text())
delta = float(np.max(abs(exact(lattice(4), 2.0)["corr"][9] - js_exact)))
if delta > 1.0e-10:
    raise AssertionError(delta)
checks.append(dict(d=2, L=4, T=2.0, method="bridge_exact", max_error=delta))
for filename in ["cut.csv", "cube.csv"]:
    capture = read_capture(cases.parent / filename)
    diff = float(abs(replay(capture) - capture.prediction).max())
    if diff > 2.0e-5:
        raise AssertionError((filename, diff))
    checks.append(
        dict(
            d=capture.dim,
            L=capture.side,
            T=capture.temperature,
            method="csv_" + capture.solver,
            max_error=diff,
        )
    )
write_json(ROOT / "artifacts/browser_parity.json", checks)
print(
    "Browser vs Python:",
    len(checks),
    "maps. Maximum absolute error",
    max(c["max_error"] for c in checks),
)

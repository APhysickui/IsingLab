"""Run a small verification or an independent full replication from the project root.

No SSH, Colab or network operations. Training uses the selected local device.
Published results are never used as training inputs, warm starts or labels.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["smoke", "research"], default="smoke")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue a prior replication using its existing settings",
    )
    a = p.parse_args()
    root = (a.folder or ROOT / "replays" / a.profile).resolve()
    if root == ROOT:
        p.error("use a new folder for replications")
    root.mkdir(exist_ok=True, parents=True)
    status = root / "run.json"
    params = dict(profile=a.profile, device=a.device, workers=a.workers)
    if status.exists():
        if not a.resume:
            p.error("replication exists, pass --resume or choose a new --folder")
        state = json.loads(status.read_text())
        if state["params"] != params:
            p.error("configuration changed, choose a fresh folder")
    else:
        if any(root.iterdir()):
            p.error("choose an empty folder to protect existing files")
        state = dict(params=params, steps={})
    data = root / "data"
    art = root / "artifacts"
    models = art / "models"
    for folder in [data, art, models]:
        folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLCONFIGDIR=str(root / ".mpl"),
    )
    start = time.perf_counter()

    def run(label, cmd):
        argv = [sys.executable, *map(str, cmd)]
        prev = state["steps"].get(label, {})
        if prev.get("complete") and prev.get("cmd") == argv:
            print("Completed", label, flush=True)
            return
        tic = time.perf_counter()
        step = dict(cmd=argv, complete=False)
        state["steps"][label] = step
        status.write_text(json.dumps(state, indent=2))
        print("Running", label, "at", round(tic - start, 1), "s", flush=True)
        with (root / (label + ".log")).open("w") as f:
            result = subprocess.run(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            print((root / (label + ".log")).read_text(errors="replace")[-2000:])
            raise SystemExit(result.returncode)
        step.update(seconds=round(time.perf_counter() - tic, 3), complete=True)
        status.write_text(json.dumps(state, indent=2))

    def exp(label, module, *args):
        run(label, ["-m", "isinglab." + module, *args])

    run("build", ["scripts/build_native.py"])
    run("tests", ["-m", "unittest", "discover", "-s", "tests", "-v"])
    for path in ["S117_votes.csv", "S117_rollcalls.csv"]:
        shutil.copy2(ROOT / "data" / path, data / path)
    spec = ["--config", a.profile]
    workers = ["--workers", a.workers]
    train = ["--device", a.device, "--data", data, "--out", models]
    m = ["--models", models]
    full = a.profile == "research"
    exp("phase", "phase", *spec, "--out", art, *workers)
    exp("base_data", "data", *spec, "--folder", data, *workers)
    exp("three_data", "data", *spec, "--folder", data, *workers, "--three", "--name", "three")
    exp("fit", "train", *spec, *train)
    for tag in ("tuned", "mixed"):
        exp("fit_" + tag, "train", *spec, *train, "--tag", tag, "--models", "neuralbp", "recurrent")
    exp("reference", "reference", *spec, "--folder", art / "reference", *workers)

    def evaluation(label, tags, opts, reference, out):
        exp(
            label,
            "transfer",
            *opts,
            *m,
            "--reference",
            reference,
            "--out",
            out,
            "--tags",
            *tags,
            "--maps",
        )

    evaluation("transfer", ["base"], spec, art / "reference", art / "transfer")
    evaluation("dimension", ["tuned", "mixed"], spec, art / "reference", art / "dimension")
    for c, options in [("scale", []), ("controls", ["--controls"])]:
        exp(
            c,
            "scaling",
            *spec,
            *m,
            *options,
            "--data",
            data,
            "--reference",
            art / "reference",
            "--out",
            art / "transfer",
            "--steps",
            1200 if full else 25,
        )
    if full:
        exp("highdim", "highdim", "--out", art / "highdim", *workers)
        exp(
            "confirm_ref",
            "reference",
            "--config",
            "confirm",
            "--folder",
            art / "confirm_ref",
            *workers,
        )
        evaluation(
            "confirm", ["base"], ["--config", "confirm"], art / "confirm_ref", art / "confirm"
        )
        for c, opts in [("scale", []), ("controls", ["--controls"])]:
            exp(
                "confirm_" + c,
                "scaling",
                "--config",
                "confirm",
                *m,
                *opts,
                "--skip-train",
                "--reference",
                art / "confirm_ref",
                "--out",
                art / "confirm",
            )
        for folder in ("latency", "latency_repeat"):
            exp(folder, "latency", *m, "--ref", art / "confirm_ref", "--out", art / folder)
        exp("bridge", "bridges", *m, *workers, "--out", art / "bridge")
    exp(
        "invdata",
        "invdata",
        *spec,
        *workers,
        "--folder",
        data,
        "--test-folder",
        art / "inverse_data",
    )
    for step in ["train", "ablate", "evaluate"]:
        exp(
            "inverse_" + step,
            "inverse",
            step,
            *spec,
            *m,
            "--data",
            data,
            "--test-folder",
            art / "inverse_data",
            "--out",
            art / "inverse",
            "--device",
            a.device,
        )
    exp("closure", "closure", *spec, "--source", art / "inverse", "--out", art / "closure")
    exp("blind", "blind", *spec, *m, "--out", art / "blind")
    exp("votes", "votes", *spec, *m, "--data", data, "--out", art / "social")
    exp("signed", "signed", *spec, *m, "--out", art / "signed")
    exp("benchmark", "samplebench", *spec, *m, "--out", art / "benchmark")
    if full:
        for stage in ["long", "critical"]:
            exp(stage, "samplebench", "--config", stage, *m, "--out", art / stage)
        exp("coupled", "coupled", *spec, *m, "--out", art / "coupled")
        exp("size_transfer", "size_transfer", *m, "--out", art / "size_transfer")
        exp("statistics", "statistics", "--artifacts", art, "--data", data)
        exp("figures", "figures", "--artifacts", art, "--out", root / "figures")
        exp("site", "publish", "--root", root)
    print(
        len(state["steps"]),
        "stages OK",
        round(time.perf_counter() - start, 1),
        "s",
        root,
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Stage our own project, run GPU jobs, retrieve only their outputs.
Requires the user's existing ssh alias or an authenticated Colab CLI.
Does not install packages, change hosts' config or stop other sessions.
"""

import argparse
import base64
import os
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = os.environ.get("ISING_REMOTE_ROOT", "D:/dev/IsingLab/study_01")
PYTHON = os.environ.get("ISING_REMOTE_PYTHON", "python")
HOST = os.environ.get("ISING_REMOTE_HOST", "rog")
OPT = [
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "UpdateHostKeys=no",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "ConnectTimeout=12",
    "-o",
    "ServerAliveInterval=30",
]
WORK = ROOT / "artifacts/tmp"
PACK = WORK / "isinglab-src.zip"


def pack():
    WORK.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(PACK, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for pat in (
            "isinglab/*.py",
            "isinglab/*.cpp",
            "isinglab/*.inc",
            "scripts/gpu_job.py",
            "configs/*.json",
            "data/*_train.npz",
            "data/*_val.npz",
            "data/*_data.json",
        ):
            for path in sorted(ROOT.glob(pat)):
                z.write(path, path.relative_to(ROOT))
    print("pack", PACK.stat().st_size, flush=True)


def retrieve(path, folder):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            dest = (folder / name).resolve()
            if not dest.is_relative_to(folder.resolve()) or dest.suffix not in {
                ".pt",
                ".json",
                ".csv",
                ".log",
                ".npz",
            }:
                raise ValueError("unexpected result: " + name)
        z.extractall(folder)
        print(len(z.namelist()), "files received", flush=True)


def ssh(cmd):
    subprocess.run(["ssh", "-T", *OPT, HOST, cmd], check=True)


def rog(verb, args):
    work = f'cd /d "{REMOTE}" && '
    py = f'"{PYTHON}" -B -u '
    if verb == "stage":
        pack()
        ssh(f'if not exist "{REMOTE}" mkdir "{REMOTE}"')
        receive = "import sys,base64,zipfile,io; z=zipfile.ZipFile(io.BytesIO(base64.b64decode(sys.stdin.buffer.read())));z.extractall();print('staged',len(z.namelist()))"
        subprocess.run(
            ["ssh", "-T", *OPT, HOST, work + py + '-c "' + receive + '"'],
            input=base64.b64encode(PACK.read_bytes()),
            check=True,
        )
    elif verb == "run":
        ssh(work + py + "-m scripts.gpu_job " + " ".join(args))
    elif verb == "fetch":
        WORK.mkdir(exist_ok=True, parents=True)
        ssh(work + py + "-m scripts.gpu_job pack")
        path = WORK / "rog-results.zip"
        send = "import base64,sys;sys.stdout.buffer.write(base64.b64encode(open('results.zip','rb').read()))"
        data = subprocess.check_output(["ssh", "-T", *OPT, HOST, work + py + '-c "' + send + '"'])
        path.write_bytes(base64.b64decode(data.strip(), validate=True))
        retrieve(path, ROOT / "artifacts")
    else:
        raise ValueError(verb)


def colab(verb, args):
    # Caller checks availability and quota first. Use an isolated named VM.
    name = os.environ.get("ISING_COLAB_NAME", "isinglab-study")

    def call(*argv, text=None):
        subprocess.run(["colab", *argv], input=text, text=True, check=True)

    if verb == "stage":
        pack()
        call("new", "-s", name, "--gpu", "T4")
        call("upload", "-s", name, str(PACK), "/content/isinglab-src.zip")
        call(
            "exec",
            "-s",
            name,
            text="import zipfile,os\nzipfile.ZipFile('/content/isinglab-src.zip').extractall('/content/isinglab')\nos.chdir('/content/isinglab')",
        )
    elif verb == "run":
        call(
            "exec",
            "-s",
            name,
            text="import os,subprocess,sys\nos.chdir('/content/isinglab')\nsubprocess.run([sys.executable,'-u','-m','scripts.gpu_job']+"
            + repr(args)
            + ",check=True)",
        )
    elif verb == "fetch":
        WORK.mkdir(exist_ok=True, parents=True)
        colab("run", ["pack"])
        dest = WORK / "colab-results.zip"
        call("download", "-s", name, "/content/isinglab/results.zip", str(dest))
        retrieve(dest, ROOT / "artifacts/colab")
    elif verb == "stop":
        call("stop", "-s", name)
    else:
        raise ValueError(verb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("host", choices=["rog", "colab"])
    ap.add_argument("verb", choices=["stage", "run", "fetch", "stop"])
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if not all(re.fullmatch(r"[.a-zA-Z0-9_-]+", t) for t in a.args):
        ap.error("expected simple job names and flags")
    (rog if a.host == "rog" else colab)(a.verb, a.args)

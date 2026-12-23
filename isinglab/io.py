"""Small, portable run records. No unpickling of datasets."""

import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def config(name="research"):
    path = Path(name)
    if not path.is_file():
        path = ROOT / "configs" / (name + ".json")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            data, indent=2, allow_nan=False, ensure_ascii=False, default=lambda v: v.tolist()
        ),
        encoding="utf8",
    )
    tmp.replace(path)


def table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def signature(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def machine():
    info = dict(
        os=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        source={p.name: signature(p)[:12] for p in sorted((ROOT / "isinglab").glob("*.py"))},
    )
    if "torch" in sys.modules:
        import torch

        info.update(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            threads=torch.get_num_threads(),
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        )
    return info


def store_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)

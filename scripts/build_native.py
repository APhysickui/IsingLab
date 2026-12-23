"""Compile optional reference sampler from this checkout only."""

import os
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "isinglab"
out = base / (
    "_chain" + (".dylib" if sys.platform == "darwin" else ".dll" if os.name == "nt" else ".so")
)
cmd = [
    os.environ.get("CXX", "c++"),
    "-std=c++17",
    "-O3",
    "-fPIC",
    "-dynamiclib" if sys.platform == "darwin" else "-shared",
    str(base / "native.cpp"),
    "-o",
    str(out),
]
subprocess.run(cmd, check=True)
print(out)

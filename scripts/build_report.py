"""Typeset the project paper and check PDF output using the local TeX installation."""

import os
import re
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
temp = root / "tmp/pdfs"
dest = root / "output/pdf/IsingLab.pdf"
temp.mkdir(exist_ok=True, parents=True)
dest.parent.mkdir(exist_ok=True, parents=True)
env = os.environ.copy()
env.update(
    TEXMFVAR=str(root / ".cache/texmf"),
    TEXMFCONFIG=str(root / ".cache/tex-config"),
    TEXMFCACHE=str(root / ".cache/texmf"),
)
for _ in range(2):
    process = subprocess.run(
        [
            "xelatex",
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory=tmp/pdfs",
            "docs/IsingLab.tex",
        ],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if process.returncode:
        raise SystemExit(process.stdout.decode("utf-8", "replace")[-1600:])
log = (temp / "IsingLab.log").read_text(errors="ignore")
if "Overfull " in log or "Missing character" in log:
    raise RuntimeError("review the TeX log")
pdf = temp / "IsingLab.pdf"
info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
if not re.search(r"Pages:\s+12\b", info):
    raise RuntimeError("expected 12 pages")
content = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode("utf-8")
for text in ("集体行为", "Wolff", "单桥", "投票", "Voteview"):
    if text not in re.sub(r"\s", "", content):
        raise RuntimeError(text)
subprocess.run(["pdftoppm", "-scale-to", "930", "-png", str(pdf), str(temp / "p")], check=True)
shutil.copyfile(pdf, dest)
print(dest, "12 pages", dest.stat().st_size, "bytes")

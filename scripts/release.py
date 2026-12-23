"""Assemble a portable snapshot with a manifest. Never includes local environments or SSH settings."""

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/release"
SOURCE_DIRS = (
    "isinglab",
    "scripts",
    "web",
    "data",
    "docs",
    "configs",
    "figures",
    "notebooks",
    "tests",
    "artifacts",
    "output/pdf",
)
ALLOWED = {
    ".py",
    ".inc",
    ".cpp",
    ".html",
    ".json",
    ".md",
    ".npz",
    ".csv",
    ".png",
    ".pdf",
    ".ipynb",
    ".tex",
    ".js",
    ".css",
    ".pt",
    ".toml",
    ".txt",
}


def collect():
    yield ROOT / "docs/.nojekyll"
    for name in [
        "README.md",
        "pyproject.toml",
        "IsingLab.html",
        "app.py",
        ".gitignore",
        ".gitattributes",
    ]:
        yield ROOT / name
    for folder in SOURCE_DIRS:
        for path in sorted((ROOT / folder).rglob("*")):
            rel = path.relative_to(ROOT)
            if any(p in ("tmp", "__pycache__") or p.startswith(".") for p in rel.parts):
                continue
            if path.is_symlink() or not path.is_file() or path.suffix not in ALLOWED:
                continue
            yield path


def make():
    OUT.mkdir(exist_ok=True, parents=True)
    f = OUT / "IsingLab.zip"
    entries = []
    pre = "IsingLab/"
    with zipfile.ZipFile(
        f.with_suffix(".part"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for path in collect():
            name = path.relative_to(ROOT).as_posix()
            b = path.read_bytes()
            sha = hashlib.sha256(b).hexdigest()
            entries.append(f"{sha}  {name}")
            z.writestr(pre + name, b)
        z.writestr(pre + "SHA256SUMS.txt", "\n".join(entries) + "\n")
    with zipfile.ZipFile(f.with_suffix(".part")) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(bad)
        for entry in entries:
            sha, name = entry.split("  ", 1)
            if hashlib.sha256(z.read(pre + name)).hexdigest() != sha:
                raise ValueError(name)
        assert pre + "artifacts/audit.json" in z.namelist()
        assert pre + "output/pdf/IsingLab.pdf" in z.namelist()
    f.with_suffix(".part").replace(f)
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    (OUT / "IsingLab.zip.sha256").write_text(digest + "  IsingLab.zip\n")
    print(len(entries), "verified files", f.stat().st_size, "bytes", digest)


if __name__ == "__main__":
    make()

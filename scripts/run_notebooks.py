"""Execute with a local Jupyter kernel. Run at the root of the repository."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--kernel", default="python3")
a = p.parse_args()
for path in sorted((root / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb, timeout=150, kernel_name=a.kernel, resources={"metadata": {"path": str(root)}}
    )
    client.execute()
    for cell in nb.cells:
        cell.metadata.pop("execution", None)
        if cell.cell_type == "code":
            assert cell.execution_count is not None
    nbformat.validate(nb)
    nbformat.write(nb, path)
    print(path.name, "passed", flush=True)

"""Entry point only inside the isolated compute directory."""

import runpy
import sys
import zipfile
from pathlib import Path

if __name__ == "__main__":
    job = sys.argv.pop(1)
    if job == "pack":
        with zipfile.ZipFile("results.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for p in Path("artifacts").rglob("*"):
                if p.suffix in {".pt", ".csv", ".json", ".npz"} and p.is_file():
                    z.write(p, p.relative_to("artifacts"))
        print("results", Path("results.zip").stat().st_size)
    else:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA missing, abort GPU job")
        free, total = torch.cuda.mem_get_info()
        print(torch.cuda.get_device_name(), torch.__version__, "free MB", free // 2**20, flush=True)
        if free < 1024**3:
            raise SystemExit("GPU occupied. Resume later.")
        torch.cuda.set_per_process_memory_fraction(min(0.4, 0.60 * free / total))
        if job not in {"train", "inverse", "gpucheck"}:
            raise ValueError("unknown job")
        runpy.run_module("isinglab." + job, run_name="__main__")

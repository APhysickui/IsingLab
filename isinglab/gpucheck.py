"""Self-contained independent checkerboard GPU test, including exact 4x4 truth.
Run using: colab run --gpu T4 --timeout 120 isinglab/gpucheck.py
"""

import json
import time

import torch


def energy(x):
    return -(x * (x.roll(1, -1) + x.roll(1, -2))).sum((-1, -2))


def check(device="cuda", samples=512, warm=256, batch=128):
    L = 4
    t = torch.tensor([1.8, 2.2691853142, 3.2], device=device)
    z = torch.arange(65536, device=device)
    grids = (
        (((z[:, None] >> torch.arange(16, device=device)) & 1) * 2 - 1).reshape(-1, 4, 4).double()
    )
    E = energy(grids)
    weights = torch.softmax(-E[None, :] / t.double()[:, None], -1)
    exact = torch.stack((weights @ E / 16, weights @ grids.mean((-1, -2)).abs()), 1)
    a = torch.arange(L, device=device)
    even = (a[:, None] + a[None, :]) % 2 == 0
    rows = []
    for seed in [11, 23, 37, 51, 79]:
        torch.manual_seed(seed)
        x = (torch.randint(2, (len(t), batch, L, L), device=device) * 2 - 1).float()
        if device == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        total = torch.zeros((len(t), 2), device=device, dtype=torch.float64)
        for sweep in range(warm + samples):
            for mask in [even, ~even]:
                h = x.roll(1, -1) + x.roll(-1, -1) + x.roll(1, -2) + x.roll(-1, -2)
                p = torch.sigmoid(2 * h / t[:, None, None, None])
                x = torch.where(mask, torch.where(torch.rand_like(x) < p, 1.0, -1.0), x)
            if sweep >= warm:
                total += torch.stack((energy(x).mean(1) / 16, x.mean((-2, -1)).abs().mean(1)), 1)
        estimate = total / samples
        if device == "cuda":
            torch.cuda.synchronize()
        rows.append(
            dict(
                seed=seed,
                seconds=time.perf_counter() - tic,
                estimate=estimate.tolist(),
                max_error=float((estimate - exact).abs().max()),
            )
        )
    return dict(
        gpu=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        torch=str(torch.__version__),
        batch=batch,
        temperatures=t.tolist(),
        exact=exact.tolist(),
        columns=["e", "abs_m"],
        warm=warm,
        samples=samples,
        rows=rows,
    )


if __name__ == "__main__":
    r = check()
    print(json.dumps(r), flush=True)
    if max(row["max_error"] for row in r["rows"]) > 0.03:
        raise RuntimeError("GPU checkerboard failed exact test")

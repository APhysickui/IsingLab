"""Reproducible forward-model training. A checkpoint includes optimizer and RNG."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .io import config, machine, signature, table, write_json
from .models import create, load_model


def datasets(files, device):
    result = []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            for key in sorted(k[:-2] for k in z if k.endswith("_K")):
                e = torch.tensor(z[key + "_edges"].T.copy(), device=device, dtype=torch.long)
                k, x, y = [
                    torch.tensor(z[key + "_" + s], device=device, dtype=torch.float32)
                    for s in ("K", "obs", "target")
                ]
                result.append((e, k, x, y))
    return result


def measure(logits, x, y):
    visible = x != 0
    count = (~visible).sum(dim=1).clamp_min(1)
    error = (logits * 0.5).tanh() - y
    mse = (error.square().masked_fill(visible, 0)).sum(dim=1) / count
    mae = (error.abs().masked_fill(visible, 0)).sum(dim=1) / count
    bce = F.binary_cross_entropy_with_logits(logits, (1 + y) / 2, reduction="none")
    return mse, mae, bce.masked_fill(visible, 0).sum(dim=1) / count


@torch.inference_mode()
def validation(model, val, batch=64):
    rows = []
    model.eval()
    for e, k, x, y in val:
        for j in (0, 1):
            out = []
            for i in range(0, len(k), batch):
                a = x[i : i + batch, j]
                out.append(model(e, k[i : i + batch], a))
            m = measure(torch.cat(out), x[:, j], y[:, j])
            rows.append(torch.stack([v.mean() for v in m]))
    score = torch.stack(rows).view(-1, 2, 3).mean(0).cpu().numpy()
    return dict(pin_mae=float(score[0, 1]), pin_mse=float(score[0, 0]), mask_nll=float(score[1, 2]))


def save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)


def fit(
    kind, seed, train, val, cfg, folder, device, tag="base", init=None, resume=True, extra=None
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    arch = dict(kind=kind, width=cfg["width"], steps=cfg["steps"])
    model = create(**arch).to(device)
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    stem = f"{tag}_{kind}_{seed}"
    best_path = folder / (stem + ".pt")
    state_path = folder / (stem + ".resume")
    if init:
        model.load_state_dict(load_model(init, device).state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0002)
    steps = cfg["iterations"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=cfg["lr"] * 0.09)
    curve = []
    start, best, elapsed = 0, float("inf"), 0
    if resume and state_path.exists():
        state = torch.load(state_path, weights_only=True, map_location=device)
        if state["cfg"] != cfg or state["extra"] != extra or state["arch"] != arch:
            raise ValueError(
                f"{stem}: incompatible checkpoint or data, choose another output directory"
            )
        model.load_state_dict(state["state"])
        opt.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
        rng.bit_generator.state = state["random"]
        start, curve, best, elapsed = state["step"], state["curve"], state["best"], state["seconds"]
    if start >= steps and best_path.exists():
        print("already complete", stem, flush=True)
        return best_path
    b = cfg["batch"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tic = time.perf_counter()
    for step in range(start + 1, steps + 1):
        model.train()
        e, k, x, y = train[int(rng.integers(len(train)))]
        idx = torch.as_tensor(rng.integers(len(k), size=b), device=device)
        masks = rng.integers(1, x.shape[1], size=b)
        mid = max(1, b // 2)
        masks[:mid] = 0
        m = torch.as_tensor(masks, device=device)
        obs, target = x[idx, m], y[idx, m]
        pred = model(e, k[idx], obs)
        mse, _, bce = measure(pred, obs, target)
        loss = mse[:mid].mean() + 0.25 * bce[mid:].mean() + 0.05 * bce[:mid].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % cfg["validate_every"] == 0 or step == steps:
            metrics = validation(model, val, b)
            seconds = elapsed + time.perf_counter() - tic
            row = dict(step=step, loss=loss.item(), seconds=seconds, **metrics)
            curve.append(row)
            score = row["pin_mae"] + 0.15 * row["mask_nll"]
            if not np.isfinite(score):
                raise FloatingPointError(row)
            base = dict(
                arch=arch, seed=seed, step=step, state=model.state_dict(), cfg=cfg, extra=extra
            )
            if score < best:
                best = score
                save(dict(**base, val=row), best_path)
            table(folder / (stem + ".csv"), curve)
            save(
                dict(
                    **base,
                    optim=opt.state_dict(),
                    sched=sched.state_dict(),
                    random=rng.bit_generator.state,
                    best=best,
                    curve=curve,
                    seconds=seconds,
                ),
                state_path,
            )
            print(
                stem,
                step,
                "pin MAE %.4f NLL %.4f %.1fs" % (row["pin_mae"], row["mask_nll"], seconds),
                flush=True,
            )
    write_json(
        folder / (stem + ".json"),
        dict(
            machine=machine(),
            device=str(device),
            cfg=cfg,
            seed=seed,
            extra=extra,
            parameters=sum(p.numel() for p in model.parameters()),
            best_score=best,
            seconds=seconds,
            peak_memory=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        ),
    )
    return best_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--models", nargs="+", default=["neuralbp", "recurrent", "plain"])
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="artifacts/models")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tag", choices=["base", "mixed", "tuned"], default="base")
    p.add_argument("--batch", type=int)
    p.add_argument("--iterations", type=int)
    p.add_argument("--threads", default=2, type=int)
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    cfg = config(args.config)
    spec = cfg["fit"]
    if args.iterations:
        spec["iterations"] = args.iterations
    if args.batch:
        spec["batch"] = args.batch
    if args.tag == "tuned":
        spec["lr"] *= 0.25
        spec["iterations"] = max(10, spec["iterations"] // 4)
    tags = {"base": ["base"], "mixed": ["base", "three"], "tuned": ["three"]}[args.tag]
    paths = [[Path(args.data) / f"{name}_{part}.npz" for name in tags] for part in ("train", "val")]
    extra = {p.name: signature(p) for group in paths for p in group}
    train, val = [datasets(group, device) for group in paths]
    if args.tag == "tuned":
        train = [(e, k[:48], x[:48], y[:48]) for e, k, x, y in train]
    print(device, torch.__version__, spec, flush=True)
    for seed in args.seeds or cfg["seeds"]:
        for kind in args.models:
            init = Path(args.out) / f"base_{kind}_{seed}.pt" if args.tag == "tuned" else None
            fit(
                kind,
                seed,
                train,
                val,
                spec,
                args.out,
                device,
                args.tag,
                init,
                not args.fresh,
                extra,
            )


if __name__ == "__main__":
    main()

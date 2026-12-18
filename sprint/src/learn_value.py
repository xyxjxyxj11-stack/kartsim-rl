"""Predict the upper range of achievable time gain after a small deviation."""

import argparse
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn


def read_rows(paths):
    rows = []
    for path in paths:
        n = Path(path).stat().st_size // (112 * 4)
        a = np.fromfile(path, np.float32, count=n * 112).reshape(n, 112)
        rows.append(a[np.isfinite(a).all(1)])
    return torch.from_numpy(np.concatenate(rows))


def fit(a):
    t0 = monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    data = read_rows(a.data)
    n = len(data)
    assert n >= 2000
    valid = min(24000, max(1000, n // 10))
    if a.block_size:
        # Keep neighboring decisions together when drawing the validation blocks.
        chunks = data.split(a.block_size)
        ids = torch.randperm(len(chunks)).tolist()
        held = min(len(chunks) - 1, max(1, round(valid / a.block_size)))
        valid = sum(len(chunks[i]) for i in ids[:held])
        data = torch.cat([chunks[i] for i in ids])
    raw = data[:, :96].contiguous()
    meta = data[:, 96:]
    std, mean = torch.std_mean(raw[valid:], 0)
    inv = 1 / (std + 0.005)
    x = ((raw - mean) * inv).clamp(-6, 6)
    values = meta[:, 8:12] + a.bootstrap * meta[:, 12:16]
    weights = torch.tensor(a.weights, dtype=torch.float32)
    y = (values @ (weights / weights.sum())).clamp(-30, 11)
    warm = meta[:, 1]
    print(
        "train",
        n,
        "samples q",
        a.quantile,
        "score targets",
        torch.quantile(y, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])).numpy(),
        flush=True,
    )
    network = nn.Sequential(
        nn.Linear(96, 192), nn.Tanh(), nn.Linear(192, 192), nn.Tanh(), nn.Linear(192, 1)
    )
    optim = torch.optim.Adam(network.parameters(), lr=a.lr, eps=1e-6)

    def obj(err):
        weight = torch.where(err > 0, a.quantile, 1 - a.quantile)
        return ((err.square() + 0.8**2).sqrt() * weight).mean()

    best = 1e6
    print(
        f"valid errors untrained {float(obj(y[:valid] - warm[:valid])):.3f}", flush=True
    )
    for epoch in range(1, a.epochs + 1):
        optim.param_groups[0]["lr"] = a.lr * (
            0.10 + 0.90 * math.cos(0.5 * math.pi * (epoch - 1) / a.epochs) ** 2
        )
        for idx in (torch.randperm(n - valid) + valid).split(a.batch):
            err = y[idx] - network(x[idx]).flatten()
            loss = obj(err)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        if epoch % 4 == 0 or epoch == 1 or epoch == a.epochs:
            with torch.no_grad():
                pred = network(x[:valid]).flatten()
                err = y[:valid] - pred
                score = float(obj(err))
                mae = float(err[y[:valid] > -4].abs().mean())
                print(
                    f"epoch {epoch} loss {score:.4f} valid-mae {mae:.3f} pct {100 * float((err < 0).float().mean()):.1f} max {pred.max():.2f} time {monotonic() - t0:.2f}",
                    flush=True,
                )
                if score < best:
                    best = score
                    tmp = Path(a.out + ".tmp")
                    with tmp.open("wb") as f:
                        for arr in (mean, inv, *network.parameters()):
                            arr.detach().numpy().astype("f").tofile(f)
                    tmp.replace(Path(a.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("data", nargs="+")
    p.add_argument("--block-size", type=int, choices=[0, 48, 192], default=0)
    p.add_argument("--bootstrap", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quantile", type=float, default=0.82)
    p.add_argument("--weights", type=float, nargs=4, default=[0.12, 0.29, 0.34, 0.25])
    fit(p.parse_args())

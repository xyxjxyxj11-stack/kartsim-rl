"""Fit a second 96-192-192-1 ranking model on matched driving alternatives.

One trial starts four cars in the same state, perturbs the controls for the same
number of ticks and simulates several candidate continuations. Samples with the
same initial segment stay together in training, validation, or the final test.
"""

import json
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from split import measure
from torch import nn
from torch.nn import functional as F


def load_model(path):
    model = nn.Sequential(
        nn.Linear(96, 192), nn.Tanh(), nn.Linear(192, 192), nn.Tanh(), nn.Linear(192, 1)
    )
    raw = torch.from_numpy(np.fromfile(path, np.float32))
    if raw.numel() != 56065 or not torch.isfinite(raw).all():
        raise ValueError("评分网络格式错误")
    mean, inv, weights = raw[:96], raw[96:192], raw[192:]
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(weights[: p.numel()].reshape_as(p))
            weights = weights[p.numel() :]
    if weights.numel():
        raise ValueError("评分网络层参数不匹配")
    return model, mean, inv


def groups(data, rounds):
    raw = np.fromfile(data, np.float32)
    if raw.size % 112 or raw.size < 112 * 48 * rounds:
        raise ValueError("模拟样本不完整")
    # The first records are trajectories. Only the last 48 rows per batch are matched trials.
    z = torch.from_numpy(raw.reshape(-1, 112)[-rounds * 48 :]).reshape(-1, 4, 112)
    if not torch.isfinite(z).all():
        raise ValueError("模拟样本含非有限值")
    h = z[:, :, 96:]
    ids = h[:, :, 6]
    if not (ids == ids[:, :1]).all() or not (ids >= 0).all():
        raise ValueError("配对样本的起点不一致")
    ref = np.loadtxt("runs/pace-reference.dat")
    line = measure(ref, np.loadtxt("runs/line"))[:, 0]
    meter = torch.from_numpy(
        np.interp(h[:, :, 0].numpy(), line, ref[:, 0]) * 0.073
    ).float()
    delta = meter - meter.mean(1, keepdim=True)
    target = (h[:, :, 8:12] + 0.44 * h[:, :, 12:16]) @ torch.tensor(
        [0.10, 0.21, 0.32, 0.37]
    )
    target = target + delta
    keep = (
        (h[:, :, 7] >= 0).all(1)
        & (delta.abs().amax(1) < 5)
        & (target.amin(1) > -19)
        & ((target.amax(1) - target.amin(1)) > 0.145)
    )
    # A genuine 120-tick rollout is independent of the networks used to score its last frame.
    actual = h[:, :, 11] + delta
    return (
        z[keep, :, :96],
        delta[keep],
        target[keep],
        actual[keep],
        ids[keep, 0].long() // 80,
    )


def partition(blocks, seed):
    unique = blocks.unique()
    if len(unique) < 3:
        raise ValueError("独立起步区段不足，请提高 --batches 后重试")
    rng = torch.Generator().manual_seed(seed)
    chunks = unique[torch.randperm(len(unique), generator=rng)]
    size = max(1, len(unique) // 6)
    test = torch.isin(blocks, chunks[:size])
    valid = torch.isin(blocks, chunks[size : 2 * size])
    return (
        (~(test | valid)).nonzero().ravel(),
        valid.nonzero().ravel(),
        test.nonzero().ravel(),
    )


def metrics(pred, label):
    choice = pred.argmax(1, keepdim=True)
    gap = label.amax(1) - label.gather(1, choice).ravel()
    return {
        "groups": len(pred),
        "regret_m": float(gap.mean()),
        "hit_pct": float(100 * (gap <= 1e-5).float().mean()),
    }


def fit(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    model, mean, inv = load_model(a.initial)
    raw, d, target, actual, blocks = groups(a.data, a.batches)
    train, valid, test = partition(blocks, a.seed)
    print(
        f"四选一有效组数共 {len(raw)}，训练 {len(train)}，验证 {len(valid)}，测试 {len(test)}",
        flush=True,
    )
    x = ((raw - mean) * inv).clamp(-6, 6)

    def forward(ids):
        return model(x[ids].reshape(-1, 96)).reshape(-1, 4) + d[ids]

    with torch.no_grad():
        before = forward(test)
        prediction = forward(train)
        # Anchor absolute values to the previous predictor. Rank differences within each
        # group come entirely from the new alternatives and their simulated progress.
        centered = target.clone()
        centered[train] += (prediction - target[train]).mean(1, keepdim=True) * 0.93
        centered.clamp_(-30, 14)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00032, eps=1.0e-6)
    best = float("inf")
    chosen = None
    for epoch in range(a.epochs + 1):
        if epoch:
            optimizer.param_groups[0]["lr"] = 0.00032 * (
                0.08 + 0.92 * math.cos(0.5 * math.pi * (epoch - 1) / a.epochs) ** 2
            )
            for ix in train[torch.randperm(len(train))].split(192):
                pred = forward(ix)
                truth = centered[ix]
                dp = pred[:, :, None] - pred[:, None, :]
                dt = (truth[:, :, None] - truth[:, None, :]).clamp(-10, 10)
                ranking = F.binary_cross_entropy_with_logits(dp, dt.sigmoid())
                err = pred - truth
                location = (err.square() + 0.25).sqrt().mean()
                spread = (
                    ((err - err.mean(1, keepdim=True)).square() + 0.35).sqrt().mean()
                )
                loss = ranking + 0.12 * location + 0.32 * spread
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
        with torch.no_grad():
            val = forward(valid)
            score = (
                0.65 * metrics(val, actual[valid])["regret_m"]
                + 0.35 * metrics(val, target[valid])["regret_m"]
            )
            if score < best:
                best = score
                chosen = epoch
                tmp = a.output.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    for values in (mean, inv, *model.parameters()):
                        values.detach().numpy().astype(np.float32).tofile(f)
                tmp.replace(a.output)
            if epoch in (0, 1, a.epochs) or epoch % 12 == 0:
                print(f"第 {epoch} 轮验证分差 {score:.4f} m", flush=True)
    if chosen is None:
        raise ValueError("未得到有效模型")
    model, _, _ = load_model(a.output)
    with torch.no_grad():
        after = forward(test)
        report = {
            "seed": a.seed,
            "batches": a.batches,
            "horizon_ticks": 120,
            "training_groups": len(train),
            "validation_groups": len(valid),
            "selected_epoch": chosen,
            "initial": metrics(before, actual[test]),
            "selected": metrics(after, actual[test]),
        }
    a.output.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("未参与选模的 1.92 秒测试", json.dumps(report), flush=True)
    print("局部测试只检查路线排序，需另跑完整两圈。")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--batches", type=int, required=True)
    p.add_argument("--epochs", type=int, default=72)
    p.add_argument("--seed", type=int, default=81)
    fit(p.parse_args())

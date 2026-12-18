"""Learn a fixed-start lap from search. Only the 82 observed values reach the driver."""

import json
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from kartsim_gym import runtime
from kartsim_gym.actions import decode_many
from kartsim_gym.baselines import ppo
from kartsim_gym.config import EnvConfig
from kartsim_gym.evaluate import race, save_actions

base = Path(__file__).resolve().parents[1]
initial = base.parent / "checkpoints/base.pt"


def check(path, repeat, expected=None, ksv=False):
    net, c = ppo.load(path)
    assert c["args"]["config_overrides"]["kart"] == 0
    config = EnvConfig(kart=0, repeat=repeat, laps=2)
    w = runtime.workspace(("village_R01",), auto_setup=False)
    record = {}
    for eng in ("native", "js"):
        ghost = path.with_suffix(".ksv") if ksv and eng == "js" else None
        t = time.monotonic()
        x = race(
            net.as_policy(True),
            w,
            "village_R01",
            config,
            engine=eng,
            ksv=ghost,
            ksv_name="PracticeV1",
        )
        print(
            eng,
            x.outcome,
            x.seconds,
            x.progress,
            x.telemetry,
            time.monotonic() - t,
            flush=True,
        )
        if expected is not None and list(expected) != x.actions:
            i = next(
                (i for i, (a, b) in enumerate(zip(expected, x.actions)) if a != b),
                min(len(expected), len(x.actions)),
            )
            raise RuntimeError(
                f"{eng} divergence at decision {i}, {expected[i : i + 5]} vs {x.actions[i : i + 5]}"
            )
        assert x.outcome == "finished"
        expected = x.actions
        record[eng] = {
            "time": x.seconds,
            "progress": x.progress,
            "outcome": x.outcome,
            "decisions": len(x.actions),
            "telemetry": x.telemetry,
        }
    assert (
        record["js"] == record["native"] and record["js"]["time"] == c["state"]["best"]
    )
    record.update(
        kart=0,
        repeat=repeat,
        track="village_R01",
        model_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    save_actions(
        x, path.with_suffix(".actions.json"), track="village_R01", config=config
    )
    path.with_suffix(".report.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    )


def distill(src, repeat, dst, iters=7200, lr=0.005, seed=0, validate=check):
    t = time.monotonic()
    torch.manual_seed(seed)
    model, c = ppo.load(initial)
    obs = torch.from_numpy(
        np.fromfile(str(src) + ".obs", dtype=np.float32).reshape(-1, 82)
    )
    a = np.loadtxt(src, dtype=np.int64).reshape(-1)
    seconds = float(np.loadtxt(str(src) + ".dat")[-1, 0] / 1000)
    assert (
        len(obs) == len(a)
        and (len(obs) - 1) * 0.016 * repeat < seconds + 0.00001
        and seconds <= len(obs) * 0.016 * repeat + 0.00001
    )
    x = model.norm(obs)
    y = torch.from_numpy(decode_many(a))
    # Retain familiar features from our PPO while reducing its policy confidence.
    with torch.no_grad():
        model.actor[-1].weight.mul_(0.08)
        model.actor[-1].bias.mul_(0.08)
    opt = torch.optim.Adam(model.actor.parameters(), lr=lr)
    offsets = torch.tensor([0, 4, 7, 9, 11])
    idx = y + offsets
    lookup = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4])
    mask = torch.ones(len(x), 13).scatter_(1, idx, 0)
    best = 100000
    for i in range(iters):
        logits = model.actor(x)
        desired = logits.gather(1, idx)[:, lookup]
        gap = (1 + logits - desired) * mask
        if i % 10 == 0:
            n = int((gap.max(1).values >= 1).sum())
            m = 1 - float(gap.max().detach())
            if i % 200 == 0 or m >= (0.20 if i < 3600 else 0.04):
                print(
                    f"{src} step {i} incorrect {n} worst gap {m:.4f} time {time.monotonic() - t:.1f}",
                    flush=True,
                )
            if m >= (0.20 if i < 3600 else 0.04):
                break
            best = min(best, n)
        loss = gap.relu().square().sum() / len(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i + 1 in (800, 1800, 3200):
            opt.param_groups[0]["lr"] *= 0.55
    else:
        raise RuntimeError(f"inadequate imitation, best error count {best}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    args = {
        **c["args"],
        "init": "checkpoints/base.pt",
        "out": "runs/local",
        "config_overrides": {"kart": 0, "repeat": repeat, "laps": 2},
        "repeat": repeat,
        "seed": seed,
        "track": "village_R01",
    }
    payload = {
        "policy": model.state_dict(),
        "args": args,
        "heads": model.heads,
        "state": {
            "best": seconds,
            "decisions": len(a),
            "rounds": i,
            "ret_var": c["state"]["ret_var"],
            "ret_count": c["state"]["ret_count"],
        },
        "kartsim_gym": {
            "track": "village_R01",
            "race_s": seconds,
            "stage": "PPO + trajectory search + fixed-start behavior cloning",
            "source": src.name,
            "sha256": sha256(src.read_bytes()).hexdigest(),
            "margin": m,
        },
    }
    tmp = dst.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(dst)
    validate(dst, repeat, a)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "check":
        check(Path(sys.argv[2]), int(sys.argv[3]), ksv=len(sys.argv) > 4)
    else:
        distill(
            Path(sys.argv[1]),
            int(sys.argv[2]),
            Path(sys.argv[3]),
            *map(int, sys.argv[4:5]),
        )

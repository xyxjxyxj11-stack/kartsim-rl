"""Make a small portable checkpoint from a trusted local training result."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "checkpoints"
TRACK = "village_R01"


def plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(plain(t) for t in v)
    if isinstance(v, Path):
        return v.name
    return v


def check_config(c):
    args = c["args"]
    sub = args.get("config_overrides", {})
    if (
        args.get("track") != TRACK
        or sub.get("kart", 0) != 0
        or args.get("kart", 0) != 0
    ):
        raise ValueError("仅接收城镇高速公路的原装练习车 V1 权重")
    if (
        sub.get("race_speed", 7) != 7
        or sub.get("race_booster", 0) != 0
        or sub.get("race_version", "国服") != "国服"
        or sub.get("laps", 2) not in (0, 2)
    ):
        raise ValueError("比赛规则不匹配")
    repeat = sub.get("repeat", args.get("repeat", 2))
    if repeat not in (1, 2):
        raise ValueError("不支持的控制频率")
    return int(repeat)


def portable(src, dst, *, method):
    c = torch.load(src, map_location="cpu", weights_only=False)
    repeat = check_config(c)
    args = plain(c["args"])
    args.update(
        out="runs/local",
        init="checkpoints/base.pt" if method != "base" else None,
        repeat=repeat,
        mlflow=False,
    )
    args["config_overrides"].update(kart=0, repeat=repeat, laps=2)
    p = {
        "policy": c["policy"],
        "heads": c["heads"],
        "state": plain(c["state"]),
        "args": args,
        "kartsim_gym": {
            "track": TRACK,
            "race_s": float(c["state"]["best"]),
            "stage": method,
        },
    }
    if "optim" in c and method != "base":
        p["optim"] = c["optim"]
    if method in ("distilled", "pulse"):
        p["args"] = {
            k: args[k]
            for k in (
                "track",
                "init",
                "repeat",
                "config_overrides",
                "seed",
                "out",
                "hidden",
            )
        }
        p["kartsim_gym"].update(
            {
                k: plain(c["kartsim_gym"][k])
                for k in ["margin", "sha256", "input_protocol"]
                if k in c["kartsim_gym"]
            }
        )
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(p, tmp)
    assert check_config(torch.load(tmp, weights_only=True)) == repeat
    tmp.replace(dst)
    return p


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


REQUIRED = (
    "base.pt",
    "ppo.pt",
    "fastest.pt",
    "fastest.actions.json",
    "pulse.pt",
    "pulse.actions.json",
    "pulse.fingering.json",
    "scores.json",
    "pace.bin",
    "pace-paired.bin",
    "value-reference.actions.json",
)


def manifest(folder=DEST):
    names = REQUIRED
    tmp = folder / "hashes.tmp"
    tmp.write_text("".join(f"{digest(folder / name)}  {name}\n" for name in names))
    tmp.replace(folder / "SHA256SUMS")


def verify_files(folder=DEST):
    data = (folder / "SHA256SUMS").read_text().splitlines()
    if sorted(row.split("  ")[-1] for row in data) != sorted(REQUIRED):
        raise ValueError("检查点文件清单不全")
    for row in data:
        h, name = row.split("  ")
        if h != digest(folder / name):
            raise ValueError("校验失败 " + name)
    return json.loads((folder / "scores.json").read_text())

"""Advance independent populations through timing gates. No splicing of vehicle states."""

import argparse
import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from split import measure


def solve(entry):
    args, meta = entry
    t = time.monotonic()
    res = subprocess.run(
        [str(x) for x in args],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        timeout=1200,
    )
    name = Path(args[3])
    if res.returncode:
        print("failed", res.returncode, name, res.stderr[-350:], flush=True)
        return None
    fields = res.stdout.split()
    if not fields or fields[0] != str(name):
        raise RuntimeError(f"无法读取分段结果 {name}")
    rec = {
        k: float(v)
        for k, v in zip(
            [
                "t",
                "s",
                "v",
                "d",
                "h",
                "slip",
                "yaw",
                "gas",
                "boost",
                "mini",
                "instant",
                "walls",
                "neural",
                "phys",
                "ref",
                "finished",
                "phase",
                "decay",
                "q",
            ],
            fields[1:],
            strict=True,
        )
    }
    rec.update(
        file=str(name),
        cmd=" ".join(map(str, args)),
        elapsed=time.monotonic() - t,
        **meta,
    )
    return rec


def run(a):
    folder = Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    ref = np.loadtxt(a.guide + ".dat")
    g = np.loadtxt("runs/line")
    refp = measure(ref, g)
    champion = a.guide
    gain = 0
    before = time.monotonic()
    gates = [
        374,
        663,
        870,
        1090,
        1355,
        1570,
        1910,
        2230,
        2510,
        2690,
        2900,
        3174,
        3420,
        3630,
    ]
    ends = [i for i in gates + [x + 3484 for x in gates[:-1]] + [7100] if i > a.start]
    if a.start:
        j = int(np.interp(a.start, refp[:, 0], ref[:, 0]) / 16)
        elite = [(str(champion), j)]
    else:
        elite = [("-", -1)]
    ranks = folder / "rank.json"
    if ranks.exists():
        old = json.loads(ranks.read_text())
        ends = [x for x in ends if x > old["s"]]
        elite = [(x["file"], -1) for x in old["top"]]
        if not elite or any(
            not Path(name).is_file() or Path(name).parent != folder for name, _ in elite
        ):
            raise RuntimeError("续跑文件不完整")
        gain = old["gain"]
    print(f"待处理 {len(ends)} 段", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as jobs:
        for end in ends:
            rng = random.Random(1233 * a.seed + end)
            refT = float(np.interp(end, refp[:, 0], ref[:, 0]) * 0.001)
            batch = []
            last = end > len(g)
            limit = round((refT - gain) / 0.016) if not last else 0
            judge = a.model
            for i in range(a.num):
                prefix, count = elite[
                    i % len(elite)
                    if i < 2 * len(elite)
                    else int(rng.random() ** 2 * len(elite))
                ]
                name = folder / f"s{end}-{i}"
                source = a.guide
                width = round(a.width * rng.uniform(0.84, 1.14))
                steps = rng.choice([10, 12, 14, 16, 16, 18, 20])
                branches = rng.choice([8, 9, 10, 10, 12])
                strategy = rng.choice([2, 2, 3, 3, 3, 3])
                temp = rng.uniform(2.45, 4.45)
                speed = rng.uniform(0.72, 1.06)
                boost = rng.uniform(0.40, 0.96)
                angle = rng.uniform(0.53, 1.09)
                critic = rng.uniform(0.19, 0.67)
                div = rng.uniform(0.32, 0.57)
                coarse = rng.uniform(0.65, 1.20)
                match = rng.uniform(0.07, 0.48)
                if i % 13 == 0:
                    temp, speed, boost, angle, critic, div, coarse, match = (
                        3.1,
                        0.86,
                        0.65,
                        0.68,
                        0.46,
                        0.45,
                        1,
                        0.30,
                    )
                    steps, branches, strategy = 16, 10, 0
                if i % 7 == 1:
                    critic = rng.uniform(0.075, 0.32)
                if last:
                    boost *= 0.32
                params = [
                    round(p, 4)
                    for p in [temp, speed, boost, angle, critic, div, coarse, match]
                ]
                scale = round(rng.uniform(0.81, 1.24), 3)
                coeff = round(rng.uniform(0.65, 0.99), 3)
                params[-2] = round(rng.uniform(0.45, 1.02), 3)
                if rng.random() < 0.64:
                    strategy = 3
                if i % 9 == 1:
                    steps, branches, strategy = rng.choice([12, 14]), 10, 3
                    params = [3.4, 0.91, 0.69, 0.8, 0.45, 0.46, 0.85, 0.24]
                    coeff = 0.92
                    scale = 1
                reserve = (
                    rng.uniform(0.55, 2.1)
                    if rng.random() < 0.72
                    else rng.uniform(0, 0.35)
                )
                if i % 8 == 0:
                    reserve = 0.0
                lim = rng.uniform(0.06, 1.04)
                timing = [
                    rng.randint(890, 1020),
                    rng.randint(2958, 2998),
                    rng.randint(4205, 4345),
                    rng.randint(6448, 6483),
                ]
                if i % 3 == 0:
                    timing = [983, 2980, 4264, 6464]
                if i % 6 == 2:
                    timing = [914, 2978, 4468, 6464]
                if i % 11 == 3:
                    timing = [963, 2956, 4295, 6430]
                if i % 8 == 4:
                    timing = [854, 2986, 4530, 6468]
                if i % 9 in (0, 1):
                    coeff = 0.81 if i % 9 else 0.91
                    params = [3.65, 0.95, 0.7, 0.76, 0.42, 0.44, 0.71, 0.15]
                    scale = 1.04
                    reserve = 1.1
                    lim = 0.55
                    steps = rng.choice([10, 12, 14, 16])
                    branches = 10
                    strategy = 3

                batch.append(
                    (
                        [
                            "./ordered",
                            prefix,
                            source,
                            name,
                            end,
                            count,
                            rng.randrange(1, 2000000000),
                            width,
                            branches,
                            steps,
                            strategy,
                            *params,
                            judge,
                            coeff,
                            scale,
                            a.reference,
                            limit,
                            round(reserve, 3),
                            round(lim, 3),
                            round(rng.uniform(-0.15, 1.1), 3) if last else 0,
                            1,
                            round(rng.uniform(0.33, 1.02), 3),
                            *timing,
                        ],
                        {"parent": prefix, "end": end, "index": i},
                    )
                )
            if not last:
                n = round(refT / 0.016)
                batch.append(
                    (
                        [
                            "./ordered",
                            champion,
                            a.guide,
                            folder / f"s{end}-ref",
                            end,
                            n,
                            0,
                            0,
                            10,
                            12,
                            0,
                            3,
                            0.85,
                            0.68,
                            0.77,
                            0.44,
                            0.46,
                            0.9,
                            0.24,
                            judge,
                            0,
                            1,
                            a.reference,
                            0,
                        ],
                        {"parent": "BASE", "end": end, "index": -1},
                    )
                )
            res = [x for x in jobs.map(solve, batch) if x]
            if not res:
                raise RuntimeError("all branches failed")
            if last:
                res = [x for x in res if x["finished"]]
                if not res:
                    raise RuntimeError("本轮没有完整完赛")
                for x in res:
                    x["score"] = -x["t"] - 0.00001 * x["walls"]
                best = sorted(res, key=lambda x: -x["score"])
                if not best[0]["finished"]:
                    raise ValueError("unfinished")
                base = refT
                gain = base - best[0]["t"]
            else:
                baseline = next((x for x in res if x["index"] == -1), None)
                if baseline is None:
                    raise RuntimeError("参考跑法丢失，已保留上一个完整分段")
                rs = baseline["s"]
                rt = baseline["t"]
                rv = baseline["v"]
                res.sort(key=lambda x: x["index"])
                for x in res:
                    rate = min(78, max(48, rv))
                    dt = x["t"] - rt
                    x["raw"] = x["s"] - rs - dt * rate
                    x["bank"] = min(6, x["gas"] * 2.9 + x["boost"] + x["mini"])
                    x["energy"] = x["instant"] * 0.0015 + x["bank"] * 1.45
                    x["dn"] = (x["neural"] - baseline["neural"]) * 0.96 - dt * 74.0
                    x["dp"] = x["phys"] - baseline["phys"] - dt * rate
                    x["dq"] = x["q"] - baseline["q"] - dt * 73
                    x["score"] = (
                        0.19 * x["dn"]
                        + 0.16 * x["dp"]
                        + 0.65 * x["dq"]
                        - 0.7 * (x["walls"] - baseline["walls"])
                    )
                    s = end % 3484

                    def balance(r, s=s):
                        if 990 <= s <= 2215:
                            fee = min(1.0, (s - 990) / 380.0) * min(
                                1.0, (2215.0 - s) / 135.0
                            )
                            now = r["gas"] * 2.9 + r["boost"] + r["mini"]
                            need = min(8.55, (2160.0 - s) / 76.0)
                            return -fee * min(4.0, max(0.0, need - now)) * 2.5
                        if 2820 <= s <= 3260:
                            now = r["gas"] * 2.9 + r["boost"] + r["mini"]
                            return -min(2.8, max(0.0, (3220.0 - s) / 68 - now)) * 1.45
                        return 0.0

                    x["score"] += balance(x) - balance(baseline)
                    excess = 0.003 if 2100 <= s < 2880 else 0.001
                    x["score"] += excess * (x["instant"] - baseline["instant"])
                    if 2550 <= s < 2920:
                        x["score"] += 0.40 * (x["energy"] - baseline["energy"])
                    x["score"] -= min(x["walls"], 5) * 1.35
                    if x["walls"] > 0:
                        x["score"] -= 2.0
                candidates = sorted(
                    [x for x in res if x["index"] >= 0], key=lambda x: -x["score"]
                )
                if not candidates:
                    raise RuntimeError("all search branches failed")
                gain = candidates[0]["score"] / 73.0
                best = []

                def pick(v, candidates=candidates, best=best):
                    for x in sorted(candidates, key=v, reverse=True):
                        if x not in best:
                            best.append(x)
                            return

                for k in range(a.elite):
                    if k < a.elite * 0.60:
                        pick(lambda x: x["score"])
                    elif k % 3 == 0:
                        pick(lambda x: x["dp"])
                    elif k % 3 == 1:
                        pick(lambda x: x["dq"])
                    else:
                        pick(lambda x: x["score"] + 0.68 * x["energy"])
                if gain < 0.005:
                    best = [baseline] + best[: a.elite - 1]
            elite = [(x["file"], -1) for x in best[: a.elite]]
            # Do not concatenate segments. Every result contains the full key prefix.
            with (folder / f"stage-{end}.jsonl").open("w") as f:
                for x in res:
                    f.write(json.dumps(x) + "\n")
            temp = ranks.with_suffix(".tmp")
            temp.write_text(
                json.dumps({"s": end, "gain": gain, "top": best[: a.elite]}, indent=2)
            )
            temp.replace(ranks)
            b = best[0]
            if last:
                print(f"完整完赛 {b['t']:.3f} 秒，参考 {refT:.3f} 秒", flush=True)
            else:
                print(
                    f"已到 {end} 米附近，保留 {len(elite)} 条路线，预计领先 {gain:+.3f} 秒，已用 {time.monotonic() - before:.0f} 秒",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--workers", type=int, required=True)
    a = p.parse_args()
    folder = Path(a.folder)
    config = json.loads((folder / "run.json").read_text())
    for key in ("width", "num", "elite", "seed", "start"):
        setattr(a, key, config[key])
    a.guide = str(folder / "teacher")
    a.model = str(folder / "pace.bin")
    a.reference = "runs/pace-reference"
    run(a)

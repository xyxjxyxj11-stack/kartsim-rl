"""Advance independent populations through timing gates. No splicing of vehicle states."""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from split import measure


def free_pct():
    if sys.platform == "darwin":
        return int(
            subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True)
            .split("free percentage:")[-1]
            .strip()
            .strip("%")
        )
    fields = {
        a.split(":")[0]: int(a.split()[1])
        for a in Path("/proc/meminfo").read_text().splitlines()
    }
    return 100 * fields["MemAvailable"] / fields["MemTotal"]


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
    champion = folder / "inc"
    arr = np.repeat(np.loadtxt(a.guide, dtype=int), int(ref[0, 0]) // 16)[
        : round(ref[-1, 0] / 16)
    ]
    np.savetxt(champion, arr, fmt="%d")
    guides = a.sources.split(",") if a.sources else [a.guide]
    gain = 0
    models = a.models.split(",") if a.models else []
    before = time.monotonic()
    ends = [
        211,
        417,
        672,
        872,
        1118,
        1330,
        1580,
        1830,
        2100,
        2310,
        2550,
        2700,
        2920,
        3155,
        3330,
        3490,
    ]
    ends = ends + [x + 3485 for x in ends[:-1]] + [7100]
    if a.step:
        ends = list(range(a.step, 6875, a.step)) + [7100]
    ends = [e for e in ends if e > a.start and e <= a.end]
    if a.start:
        j = int(np.interp(a.start, refp[:, 0], ref[:, 0]) / 16)
        elite = [(str(champion), j)]
    else:
        elite = [("-", -1)]
    if a.prefix:
        elite = [(a.prefix, -1)]
    history = folder / "history.jsonl"
    ranks = folder / "rank.json"
    if a.resume and ranks.exists():
        old = json.loads(ranks.read_text())
        ends = [x for x in ends if x > old["s"]]
        elite = [(x["file"], -1) for x in old["top"]]
        gain = old["gain"]
    elif ranks.exists():
        raise RuntimeError(f"{ranks} already exists, use --resume or a new directory")
    print("run", vars(a), "reference", ref[-1, 0] / 1000, flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as jobs:
        for end in ends:
            rng = random.Random(1233 * a.seed + end)
            free = free_pct()
            if free < 25:
                raise RuntimeError("memory reserve reached")
            refT = float(np.interp(end, refp[:, 0], ref[:, 0]) * 0.001)
            batch = []
            last = end > len(g)
            limit = round((refT - gain) / 0.016) if a.same_time and not last else 0
            judge = models[0] if models else "-"
            for i in range(a.num):
                prefix, count = elite[
                    i % len(elite)
                    if i < 2 * len(elite)
                    else int(rng.random() ** 2 * len(elite))
                ]
                name = folder / f"s{end}-{i}"
                source = guides[rng.randrange(len(guides))]
                width = round(a.width * rng.uniform(0.84, 1.14))
                steps = rng.choice([10, 12, 14, 16, 16, 18, 20])
                branches = rng.choice([8, 9, 10, 10, 12])
                strategy = rng.choice([0, 1, 2, 2, 2, 2])
                temp = rng.uniform(2.45, 4.45)
                speed = rng.uniform(0.72, 1.06)
                boost = rng.uniform(0.40, 0.96)
                angle = rng.uniform(0.53, 1.09)
                critic = rng.uniform(0.19, 0.67)
                div = rng.uniform(0.32, 0.57)
                coarse = rng.uniform(0.65, 1.20)
                match = rng.uniform(0.07, 0.48)
                if i % 7 == 0:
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
                coeff = round(rng.uniform(0.34, 0.91), 3) if models else 0
                if i % 8 == 3:
                    coeff = 0.02
                if not models:
                    coeff = 0
                pick_model = rng.choice(models) if models else "-"
                scale = round(rng.uniform(0.81, 1.24), 3)
                if a.value_focus and models:
                    coeff = round(rng.uniform(0.55, 0.95), 3)
                    coarse = round(rng.uniform(0.45, 1.02), 3)
                    params[-2] = coarse
                batch.append(
                    (
                        [
                            "./sector",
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
                            pick_model,
                            coeff,
                            scale,
                            a.reference,
                            limit,
                        ],
                        {"parent": prefix, "end": end, "index": i},
                    )
                )
            if not last:
                n = round(refT / 0.016)
                batch.append(
                    (
                        [
                            "./sector",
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
                for x in res:
                    x["score"] = -x["t"] - 0.00001 * x["walls"]
                best = sorted(res, key=lambda x: -x["score"])
                if not best[0]["finished"]:
                    raise ValueError("unfinished")
                base = refT
                gain = base - best[0]["t"]
            else:
                baseline = next(x for x in res if x["index"] == -1)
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
                    x["score"] = (0.6 * x["dn"] + 0.4 * x["dp"]) - 0.6 * (
                        x["walls"] - baseline["walls"]
                    )
                    if models:
                        x["dq"] = x["q"] - baseline["q"] - dt * 73
                        x["score"] = (
                            0.24 * x["dn"]
                            + 0.26 * x["dp"]
                            + 0.50 * x["dq"]
                            - 0.7 * (x["walls"] - baseline["walls"])
                        )
                        if 1350 <= end % 3485 <= 2180:
                            x["score"] += 0.45 * (x["energy"] - baseline["energy"])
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
                    if k < a.elite * 0.5:
                        pick(lambda x: x["score"])
                    elif k % 3 == 0:
                        pick(lambda x: x["dp"])
                    elif k % 3 == 1:
                        pick(lambda x: x["dn"])
                    else:
                        pick(lambda x: x["score"] + 0.68 * x["energy"])
                if a.fallback and gain < 0:
                    best = [baseline] + best[:-1]
            elite = [(x["file"], -1) for x in best[: a.elite]]
            with history.open("a") as f:
                for x in res:
                    f.write(json.dumps(x) + "\n")
            temp = ranks.with_suffix(".tmp")
            temp.write_text(
                json.dumps({"s": end, "gain": gain, "top": best[: a.elite]}, indent=2)
            )
            temp.replace(ranks)
            b = best[0]
            print(
                f"{end:4d} t {b['t']:.3f}/{refT:.3f} v {b['v']:.1f} reserve {b['gas'] + b['boost'] / 2.9:.2f} net lead {gain:+.3f} {b['file']} free {free:.0f}% elapsed {time.monotonic() - before:.1f}s",
                flush=True,
            )
            if last:
                print(f"FINAL {b['t']:.3f} {b['file']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    for k, v in {
        "width": 96,
        "num": 16,
        "workers": 4,
        "elite": 5,
        "seed": 120,
        "start": 0,
        "end": 7200,
        "step": 0,
    }.items():
        p.add_argument("--" + k, default=v, type=int)
    p.add_argument("--guide", default="runs/incumbent")
    p.add_argument("--reference", default="runs/pace-reference")
    p.add_argument("--models")
    p.add_argument("--same-time", action="store_true")
    p.add_argument("--value-focus", action="store_true")
    p.add_argument("--sources")
    p.add_argument("--prefix")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fallback", action="store_true")
    run(p.parse_args())

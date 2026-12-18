"""Continue the practice-kart run on a new computer. All training happens locally."""

import argparse
import datetime
import json
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from kartsim_gym import backend, fingering, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.config import EnvConfig
from kartsim_gym.evaluate import race, save_actions
from pack import (
    DEST,
    ROOT,
    TRACK,
    check_config,
    digest,
    manifest,
    portable,
    verify_files,
)

S = ROOT / "sprint"
PY = sys.executable
FAST = DEST / "fastest.pt"
PPO = DEST / "ppo.pt"
BASE = DEST / "base.pt"
PULSE = DEST / "pulse.pt"
PROTOCOL = "kart-throttle-pulse-v1"


def pulse_model(path):
    meta = torch.load(path, map_location="cpu", weights_only=False)
    protocol = meta.get("kartsim_gym", {}).get("input_protocol")
    if protocol and (protocol != PROTOCOL or check_config(meta) != 1):
        raise ValueError("指法编码或控制频率不符")
    return protocol == PROTOCOL


def pulse_race(path, ws, dest, expected=None):
    sys.path.insert(0, str(S / "src"))
    try:
        from edge_eval import evaluate
    finally:
        sys.path.pop(0)
    if not pulse_model(path):
        raise ValueError("该文件没有同帧松油标记")
    info, actions = evaluate(path, dest, expected, workspace=ws)
    meta = torch.load(path, map_location="cpu", weights_only=True)
    if info["seconds"] != meta["state"]["best"]:
        raise ValueError("网络实测与存档成绩不符")
    return info, actions


def update_pulse(path, ws, initial=False):
    scores = (
        json.loads((DEST / "scores.json").read_text()) if initial else verify_files()
    )
    with tempfile.TemporaryDirectory(dir=DEST) as folder:
        tmp = Path(folder)
        dst = tmp / "pulse.pt"
        portable(path, dst, method="pulse")
        info, actions = pulse_race(dst, ws, tmp / "pulse.fingering.json")
        seconds = info["seconds"]
        if "pulse" in scores and seconds >= scores["pulse"]["seconds"]:
            print("未超过同帧松油模型，保留原文件")
            return
        scores["pulse"] = {
            "seconds": seconds,
            "repeat": 1,
            "method": "pulse",
            "events": info["events"],
            "wall_ticks": info["wall_ticks"],
        }
        seq = {
            "input_protocol": PROTOCOL,
            "track": TRACK,
            "kart": 0,
            "laps": 2,
            "repeat": 1,
            "actions": actions,
        }
        (tmp / "pulse.actions.json").write_text(json.dumps(seq, indent=1) + "\n")
        (tmp / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
        for f in tmp.iterdir():
            f.replace(DEST / f.name)
        manifest()
        print(f"本机同帧松油模型更新为 {seconds:.3f} s")


def verify_pulse(ws, scores):
    prepare(ws, proof_only=True)
    seq = json.loads((DEST / "pulse.actions.json").read_text())
    if not (
        seq["track"] == TRACK
        and seq["input_protocol"] == PROTOCOL
        and seq["kart"] == 0
        and seq["repeat"] == 1
        and seq["laps"] == 2
    ):
        raise ValueError("同帧松油参考指法不符")
    with tempfile.TemporaryDirectory(dir=S / "runs") as folder:
        dest = Path(folder) / "verified.json"
        info, _ = pulse_race(PULSE, ws, dest, seq["actions"])
        if (
            info["seconds"] != scores["pulse"]["seconds"]
            or dest.read_bytes() != (DEST / "pulse.fingering.json").read_bytes()
        ):
            raise ValueError("指法与原记录不符")


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def load_env():
    w = runtime.workspace((TRACK,), auto_setup=False)
    if not w.upstream.pinned:
        raise RuntimeError("模拟器版本不匹配")
    return w


def timed(path, ws, expected=None, actions=None):
    m, c = ppo.load(path)
    cfg = EnvConfig(kart=0, laps=2, repeat=check_config(c))
    times = []
    for engine in ("native", "js"):
        trial = race(m.as_policy(True), ws, TRACK, cfg, engine=engine)
        print(
            f"{path.name} {engine} {trial.outcome} {trial.seconds} s / {len(trial.actions)} decisions / wall {trial.telemetry['wall_kmh']:.3f} km/h"
        )
        if (
            trial.outcome != "finished"
            or expected is not None
            and trial.seconds != expected
        ):
            raise ValueError("成绩未能复现")
        if actions is not None and actions != trial.actions:
            raise ValueError("动作序列不一致")
        actions = trial.actions
        times.append(trial.seconds)
    if times[0] != times[1]:
        raise ValueError("两套引擎计时不一致")
    return trial, cfg


def verify(ws):
    scores = verify_files()
    for p in [FAST, PPO, BASE]:
        a = None
        if p == FAST:
            seq = json.loads((DEST / "fastest.actions.json").read_text())
            if seq["track"] != TRACK or seq["config"]["kart"] != 0:
                raise ValueError("指法与赛道或车辆不匹配")
            a = seq["actions"]
        timed(p, ws, scores[p.stem]["seconds"], a)
    verify_pulse(ws, scores)
    print("通过。原装练习车 V1，国服标准，个人两圈，计时精度 16 ms。")


def improve(path, ws, role="fastest"):
    scores = verify_files()
    r, config = timed(path, ws)
    if r.seconds >= scores[role]["seconds"]:
        print("未超过已保存成绩，保留原文件")
        return
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if r.seconds != raw["state"]["best"]:
        raise ValueError("请使用与评估成绩一致的 best.pt")
    method = "distilled" if "margin" in raw.get("kartsim_gym", {}) else "ppo"
    if role == "ppo" and method != "ppo":
        raise ValueError("PPO 检查点必须来自原训练器")
    with tempfile.TemporaryDirectory(dir=DEST) as td:
        tmp = Path(td)
        dst = tmp / (role + ".pt")
        portable(path, dst, method=method)
        timed(dst, ws, r.seconds, r.actions)
        if role == "fastest":
            save_actions(r, tmp / "fastest.actions.json", track=TRACK, config=config)
        scores[role] = {"seconds": r.seconds, "repeat": config.repeat, "method": method}
        (tmp / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
        for f in tmp.iterdir():
            f.replace(DEST / f.name)
        manifest()
    print(f"本地 {role} 更新为 {r.seconds:.3f} s")


def free_pct():
    if platform.system() == "Darwin":
        out = subprocess.check_output(
            ["/usr/bin/memory_pressure", "-Q"], timeout=10, text=True
        )
        return int(re.search(r"free percentage:\s*(\d+)%", out).group(1))
    fields = {
        a.split(":")[0]: int(a.split()[1])
        for a in Path("/proc/meminfo").read_text().splitlines()
    }
    return 100 * fields["MemAvailable"] / fields["MemTotal"]


def guarded(command, cwd, log, deadline=None):
    if free_pct() < 25:
        raise RuntimeError("可用内存低于 25%，暂不启动")
    with log.open("w") as f:
        p = subprocess.Popen(command, cwd=cwd, start_new_session=True)
        try:
            while p.poll() is None:
                free = free_pct()
                print(time.time(), round(free, 1), file=f, flush=True)
                if free < 25:
                    raise RuntimeError("可用内存低于 25%，已要求停止")
                if deadline and time.monotonic() > deadline:
                    raise TimeoutError("超过训练时间及额外的收尾时间")
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    pass
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, command)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def train(a):
    if (
        not 0 < a.minutes <= 10080
        or not 1 <= a.workers <= 32
        or not 1 <= a.threads <= 32
    ):
        raise ValueError("请检查训练分钟数、进程和线程数")
    model = a.init.resolve()
    if pulse_model(model):
        raise ValueError(
            "同帧松油策略使用 bash kart optimize，常规 PPO 使用 bash kart train 60"
        )
    w = load_env()
    _, c = ppo.load(model)
    repeat = check_config(c)
    if a.child:
        cfg = {
            "kart": 0,
            "repeat": repeat,
            "laps": 2,
            "race_speed": 7,
            "race_booster": 0,
            "official": 0.56,
            "weak_start": 0.25,
            "wall_speed_penalty": 0.085,
            "mini_boost_reward": 0.15,
        }
        args = ppo.Args(
            track=TRACK,
            out=a.child,
            minutes=a.minutes,
            init=model,
            seed=a.seed,
            num_workers=a.workers,
            envs_per_worker=32,
            threads=a.threads,
            chain="polish",
            engine="native",
            lr=0.00015,
            entropy=0.003,
            eval_every=12,
            config_overrides=cfg,
        )
        result = ppo.train(args)
        print("训练完成", result.get("best_s"), a.child)
        return
    out = ROOT / "runs" / ("ppo-" + stamp())
    out.mkdir(parents=True)
    print(f"原装练习车 V1 从 {model.name} 起步，保存至 {out}")
    print("Ctrl+C 可停止。检查点保留在上述目录。")
    guarded(
        [PY, "-u", __file__, *sys.argv[1:], "--child", str(out)],
        ROOT,
        out / "free_memory.log",
        time.monotonic() + 60 * a.minutes + 150,
    )
    if (out / "best.pt").exists():
        timed(out / "best.pt", w)
    elif (out / "last.pt").exists():
        print("本次未产生有效最好成绩，最后权重保存在 last.pt")


def export(ws, path):
    r, _ = timed(path, ws)
    out = ROOT / "runs" / ("fingering-" + stamp() + ".json")
    out.parent.mkdir(exist_ok=True)
    f = fingering.export(path, out, ws, TRACK)
    summary = f.summary()
    replay = fingering.replay(out, ws)
    print(summary, replay)
    if (
        summary["kart"] != 0
        or replay["dual_boost_auto"]
        or not replay["reproduced"]
        or replay["race_s"] != r.seconds
    ):
        raise RuntimeError("回放与原成绩不一致，不采用")
    print(out)


def prepare(w, proof_only=False, *, follow=False, finish=False, pursuit=False):
    # Build the local scene via KartSim's own exporter. No game resource in git.
    sim = S / "sim"
    runs = S / "runs"
    for d in [sim, runs]:
        d.mkdir(parents=True, exist_ok=True)
    argv = EnvConfig(kart=0, laps=2).argv(w.track_file(TRACK).name, 1, 7, "eval", 2)
    cmd = backend._native_command(w, argv, w.env())
    if not isinstance(cmd, list):
        raise TypeError(cmd)
    if not (sim / "0.kns").exists() or digest(Path(cmd[1])) != digest(sim / "0.kns"):
        shutil.copyfile(cmd[1], sim / "0.kns")
    src = S / "src"
    targets = (
        ["edgeproof"]
        if proof_only
        else ["edgeproof", "trace", "hybrid", "sector", "dataset", "ordered"]
    )
    if follow:
        targets.append("follow")
    if finish:
        targets.append("finish")
    if pursuit:
        targets.append("pursuit")
    build = [
        n
        for n in targets
        if not (S / n).exists()
        or max(
            p.stat().st_mtime
            for p in [
                *src.glob("*.hpp"),
                src / (n + ".cpp"),
                src / "hybrid.cpp",
                src / "sector.cpp",
                src / "ordered.cpp",
                S / "build.sh",
            ]
        )
        > (S / n).stat().st_mtime
    ]
    if build:
        subprocess.run(["bash", "build.sh", *build], cwd=S, check=True)
    if proof_only:
        return
    subprocess.run([PY, "src/export.py", BASE, "runs/orig.bin"], cwd=S, check=True)
    pulse = json.loads((DEST / "pulse.actions.json").read_text())
    if (
        pulse["input_protocol"] != PROTOCOL
        or pulse["kart"] != 0
        or pulse["track"] != TRACK
    ):
        raise ValueError("同帧松油检查点不符")
    (runs / "ordered-base").write_text("".join(f"{key}\n" for key in pulse["actions"]))
    subprocess.run(
        [
            "./edgeproof",
            "actions",
            "runs/ordered-base",
            "runs/ordered-base.keys",
            "runs/ordered-base.dat",
        ],
        cwd=S,
        check=True,
    )

    def trace_to(name, seq, mode="ppo"):
        (runs / name).write_text("".join(f"{a}\n" for a in seq))
        with (runs / (name + ".dat")).open("w") as f:
            subprocess.run(
                ["./trace", "sim/0.kns", "16", mode],
                cwd=S,
                stdout=f,
                text=True,
                input=(runs / name).read_text(),
                check=True,
            )

    if not (runs / "line").exists():
        r, _ = timed(BASE, w, verify_files()["base"]["seconds"])
        trace_to("reference", r.actions)
        subprocess.run(
            [PY, "src/line.py", "runs/reference.dat", "runs/line", "21", "2.3"],
            cwd=S,
            check=True,
        )
    for name, file in [
        ("incumbent", "fastest.actions.json"),
        ("pace-reference", "value-reference.actions.json"),
    ]:
        data = json.loads((DEST / file).read_text())
        if (
            data["repeat"] not in (1, 2)
            or data["config"]["kart"] != 0
            or data["track"] != TRACK
        ):
            raise ValueError("参考路线的车辆、地图或控制频率不匹配")
        trace_to(name, data["actions"], "pair" if data["repeat"] == 2 else "one")
    if not (runs / "reference").is_file():
        r, _ = timed(BASE, w, verify_files()["base"]["seconds"])
        trace_to("reference", r.actions)


def value_args(a, name, index, source):
    if a.width > 1300:
        raise ValueError("路线评估模式的宽度上限为 1300")
    if a.value.stat().st_size != 224260:
        raise ValueError("路线评估网络文件格式不符")
    rng = random.Random(a.seed + index)
    params = [10, 14, 2, 3.3, 0.91, 0.69, 0.8, 0.45, 0.46, 0.85, 0.24]
    weight = 0.75
    pressure = 1.0
    if a.width >= 512:
        params = [10, 14, 2, 3.65, 0.95, 0.7, 0.76, 0.42, 0.44, 0.71, 0.15]
        weight = 0.95
        pressure = 1.04
    if index:
        params = [
            10,
            rng.choice([12, 14, 16, 18]),
            rng.choice([0, 1, 2, 2]),
            round(rng.uniform(2.6, 4.3), 2),
            0.86,
            0.66,
            0.76,
            0.44,
            0.47,
            0.9,
            0.25,
        ]
        weight = round(rng.uniform(0.42, 0.86), 2)
        pressure = round(rng.uniform(0.84, 1.21), 2)
    argv = [
        "./sector",
        "-",
        source,
        name,
        7100,
        -1,
        a.seed + index,
        a.width,
        *params,
        a.value.resolve(),
        weight,
        pressure,
        "runs/pace-reference",
    ]
    if a.planner in ("pulse", "curve"):
        argv[0] = "./ordered"
        argv[9] = 12 if not index else rng.choice([10, 12, 14, 16])
        argv[10] = 3 if not index else rng.choice([2, 3, 3, 3])
        if not index:
            argv[11:19] = [3.65, 0.95, 0.70, 0.76, 0.42, 0.44, 0.71, 0.15]
            argv[20:22] = [0.89, 1.07]
        reserve = 1.04 if not index else round(rng.uniform(0.40, 1.65), 3)
        slip = 0.60 if not index else round(rng.uniform(0.16, 1.25), 3)
        frequency = 0.61 if not index else round(rng.uniform(0.25, 1.22), 3)
        argv.extend([0, reserve, slip, 0.14, 1, frequency])
        if not index:
            argv.extend([973, 2980, 4312, 6467])
        elif index % 6:
            argv.extend(
                [
                    rng.randint(900, 1020),
                    rng.randint(2958, 2998),
                    rng.randint(4205, 4485),
                    rng.randint(6448, 6483),
                ]
            )
        else:
            argv.extend([0, 0, 0, 0])
        if not index:
            argv.extend([2, 1, 0.42])
        elif index % 3 != 1:
            argv.extend(
                [rng.choice([1, 2, 2, 3]), 1, round(rng.uniform(0.16, 1.12), 3)]
            )
    if a.planner == "curve":
        # The old and new time predictors are consulted in parallel. A single branch
        # also has access to the previous driver, the remaining ones use base PPO.
        if a.width > 1166:
            raise ValueError("curve 模式同时展开 12 条分支，宽度上限为 1166")
        argv[8] = 12
        argv[10] = 3
        if not index:
            argv[20:22] = [0.90, 1.08]
            argv[24:26] = [1.24, 0.49]
            argv[28:33] = [0.70, 973, 2995, 4265, 6482]
            argv[33:] = [2, 1, 0.51]
            features = [0.51, 0.8798, 0.51, 0.68, 0.44]
            student_mix = 0.82
        else:
            argv[33:] = [rng.choice([1, 2, 2, 3]), 1, round(rng.uniform(0.21, 0.8), 3)]
            features = [
                round(rng.uniform(0.25, 0.95), 3),
                round(rng.uniform(0.878, 0.884), 4),
                round(rng.uniform(0.22, 0.97), 3),
                round(rng.uniform(0.24, 1.22), 3),
                round(rng.uniform(0.1, 0.76), 3),
            ]
            student_mix = round(rng.uniform(0.25, 0.94), 3)
        argv.extend(
            [
                *features,
                (a.paired_value or (DEST / "pace-paired.bin")).resolve(),
                student_mix,
                "runs/previous-driver.bin",
                1,
            ]
        )
    return list(map(str, argv))


def meter_cut(source, meter):
    """Count inputs preceding the requested distance on the guide's two-lap line."""
    import numpy as np

    sys.path.insert(0, str(S / "src"))
    try:
        from split import measure
    finally:
        sys.path.pop(0)
    traces = np.loadtxt(S / (source + ".dat"))
    line = np.loadtxt(S / "runs/line")
    distance = measure(traces, line)[:, 0]
    return int(np.searchsorted(distance, meter))


def focus_args(a, name, index, source):
    """Compare activation points with a shared prefix, model, seed and search width."""
    count = meter_cut(source, a.from_meter)
    # Seven different activation distances, then change seed and proposal settings.
    shifts = [0, -34, 18, 30, -14, 10, 40]
    batch, slot = divmod(index, len(shifts))
    windows = (
        [973, 2995, 4265, 6482] if a.planner == "curve" else [973, 2980, 4312, 6466]
    )
    goal = next(
        (j for j, s in enumerate(windows) if s >= a.from_meter), len(windows) - 1
    )
    past_last_window = a.from_meter > windows[-1] + max(shifts)
    windows[goal] += shifts[slot]
    args = value_args(a, name, batch, source)
    args[1] = source
    args[5] = str(count)
    # Past the last activation, changing a distance alone would rerun the same turn.
    args[6] = str(a.seed + batch * 29 + (slot if past_last_window else 0))
    if not batch and a.planner == "pulse":
        args[13] = "0.55"
    args[29:33] = list(map(str, windows))
    if len(args) > 34:
        args[34] = "1" if a.planner == "curve" else "0"
    return args


def pursuit_prefix(a, source):
    # Resolve meter positions once on the starting champion, never on an
    # incomplete prefix or a later winner. Only the consumed keys are required.
    cut = a.cut
    if a.from_meter is not None:
        cut = meter_cut(source, a.from_meter)
    path = a.prefix.resolve() if a.prefix else S / source
    if not path.is_file():
        raise ValueError(f"找不到前段按键文件 {path}")
    locked = []
    with path.open("rb") as f:
        while cut is None or len(locked) < cut:
            line = f.readline(64)
            if not line:
                break
            key = line.strip()
            if len(line) == 64 or not key.isdigit() or int(key) >= 96:
                raise ValueError(
                    f"{path} 第 {len(locked) + 1} 行应为一个 0 到 95 的动作编号"
                )
            locked.append(str(int(key)).encode())
            if len(locked) >= 8000:
                raise ValueError("前段过长，请用 --cut 指定少于 8000 帧的前段")
    if cut is None and not locked:
        raise ValueError("前段按键文件为空")
    if cut is not None and len(locked) != cut:
        raise ValueError(f"前段只有 {len(locked)} 帧，无法锁定 {cut} 帧")
    print(f"锁定前 {len(locked)} 帧，前段来自 {path}")
    return os.path.relpath(path, S), locked


def pursuit_args(a, name, index, source, prefix, cut):
    # Energy uses one measured preset throughout. Only the seed and the
    # verified guide can change between rounds. Preserve the original sweep.
    energy = getattr(a, "energy", False)
    stride, penalty, gain = (
        (8, ".56", ".89"),
        (7, ".52", ".92"),
        (9, ".60", ".86"),
    )[0 if energy else index % 3]
    args = [
        "./pursuit",
        source,
        prefix,
        name,
        str(cut),
        str(a.ahead),
        str(a.width),
        str(stride),
        str(a.seed + index),
        "14" if energy else "13",
        penalty,
        gain,
        ".08",
        ".31",
        ".75",
        ".64",
        "0",
        "1",
        "75",
        "0",
    ]
    if energy:
        args.append("--energy")
    return args


def fit_value(a, w):
    if not 1 <= a.batches <= 5000 or not 1 <= a.epochs <= 5000:
        raise ValueError("batches 和 epochs 的可用范围是 1 到 5000")
    if a.paired:
        a.from_best = True
    prepare(w, follow=a.from_best)
    name = "runs/value-" + stamp()
    if a.from_best:
        command = [
            "./follow",
            name + ".data",
            str(a.seed),
            str(a.batches),
            DEST / "pace.bin",
            "runs/ordered-base",
            "runs/incumbent",
        ]
        options = [
            "--block-size",
            "192",
            "--bootstrap",
            "0.88",
            "--quantile",
            "0.77",
            "--weights",
            "0.20",
            "0.32",
            "0.32",
            "0.16",
        ]
    else:
        command = [
            "./dataset",
            "runs/pace-reference",
            name + ".data",
            str(a.seed),
            str(a.batches),
            "runs/reference",
            "runs/pace-reference",
        ]
        options = []
    if a.paired:
        command.append("--paired")
        options = [
            "--initial",
            DEST / "pace-paired.bin",
            "--seed",
            str(a.seed),
            "--batches",
            str(a.batches),
        ]
    guarded(command, S, S / (name + ".memory"))
    guarded(
        [
            PY,
            "-u",
            "src/learn_pairs.py" if a.paired else "src/learn_value.py",
            name + ".bin",
            name + ".data",
            "--epochs",
            str(a.epochs),
            *options,
        ],
        S,
        S / (name + ".fit-memory"),
    )
    if a.paired:
        print(
            f"可用 bash kart optimize 3 --planner curve --paired-value sprint/{name}.bin 比较完整用时"
        )
        return
    mode = "optimize 3" if a.from_best else "search"
    print(
        f"新评分网络已保存，可用 bash kart {mode} --value sprint/{name}.bin 比较完整用时"
    )


def fit_driver(name, repeat, pulse=False):
    command = (
        [PY, "-u", "src/pulse_fit.py", name, name + ".pt"]
        if pulse
        else [PY, "-u", "src/distill.py", name, str(repeat), name + ".pt", "12000"]
    )
    guarded(
        command,
        S,
        S / (name + ".fit-memory"),
    )
    print("双引擎复验通过", S / (name + ".pt"))
    print("仅在确认更快后升级本地记录，可运行 bash kart promote sprint/" + name + ".pt")


def search_round(a, name, args, index, locked):
    """Run one planner and optionally refine only its unlocked suffix."""
    row = {"run": name, "args": args, "verified": False}
    try:
        guarded(args, S, S / (name + ".memory"))
    except subprocess.CalledProcessError as exc:
        if a.planner != "pursuit" or exc.returncode != 3:
            raise
        # No action, trace or observation file is produced for an unfinished run.
        row.update(returncode=3, seconds=None)
        return row

    def measured(stem):
        if locked and (S / stem).read_bytes().splitlines()[: len(locked)] != locked:
            raise ValueError("检测到指定起点前的输入被改变，已放弃候选")
        last = (S / (stem + ".dat")).read_text().splitlines()[-1]
        return float(last.split()[0]) * 0.001

    seconds = measured(name)
    polish = getattr(a, "polish", 0)
    if polish:
        span = min(394, len((S / name).read_bytes().splitlines()) - len(locked))
        if span >= 4:
            refined = name + "-finish"
            extra = [
                "./finish",
                name,
                refined,
                str(span),
                str(polish),
                str(a.seed + 142 + index),
                "0.033",
            ]
            print(f"冲线微调前 {seconds:.3f} s，最多试 {polish} 组按键")
            guarded(extra, S, S / (refined + ".memory"))
            row.update(polish=extra, before_polish=round(seconds, 3))
            if (S / (refined + ".dat")).exists():
                result = measured(refined)
                if result < seconds:
                    row["run"], seconds = refined, result
    row["seconds"] = round(seconds, 3)
    return row


def search(a, w):
    if a.paired_value and (
        a.planner != "curve"
        or not a.paired_value.is_file()
        or a.paired_value.stat().st_size != 224260
    ):
        raise ValueError("配对评分网络仅适用于 curve 模式，必须指定有效的网络文件")
    if not 8 <= a.width <= 1300:
        raise ValueError("width 可选范围 8 到 1300")
    if not 1 <= a.rounds <= 5000:
        raise ValueError("轮数应在 1 到 5000 之间")
    pursuit = a.planner == "pursuit"
    pulse = a.planner in ("pulse", "curve", "pursuit")
    focus = getattr(a, "from_meter", None)
    if not pursuit and focus == 0:
        focus = None  # Legacy planners use zero to start at the grid.
    if focus is not None and (not pulse or not 1 <= focus <= 6900):
        raise ValueError(
            "指定位置优化仅支持 pulse、curve 和 pursuit，起点需在 1 到 6900 米之间"
        )
    polish = getattr(a, "polish", 0)
    if polish and (not pulse or not 1 <= polish <= 1000000):
        raise ValueError(
            "冲线微调仅支持 pulse、curve 和 pursuit，次数需在 1 到 1000000 之间"
        )
    if pursuit:
        branches, capacity = (14, 15000) if getattr(a, "energy", False) else (13, 13000)
        if a.width > capacity // branches:
            raise ValueError(
                f"pursuit 每次展开 {branches} 条分支，宽度上限为 {capacity // branches}"
            )
        if a.cut is not None and not 0 <= a.cut < 8000:
            raise ValueError("--cut 应在 0 到 7999 帧之间")
        if not -8000 <= a.ahead <= 8000:
            raise ValueError("--ahead 应在 -8000 到 8000 帧之间")
        last_seed = a.seed + a.rounds - 1 + (142 if polish else 0)
        if a.seed < -(2**31) or last_seed >= 2**31:
            raise ValueError("搜索和微调的种子必须在 32 位有符号整数范围内")
    prepare(w, finish=bool(polish), pursuit=pursuit)
    repeat = 2 if a.planner == "hybrid" else 1
    if a.planner == "curve":
        subprocess.run(
            [PY, "src/export.py", PULSE, "runs/previous-driver.bin"], cwd=S, check=True
        )
    record = verify_files()["pulse" if pulse else "fastest"]["seconds"]
    prefix = "runs/experiment-" + stamp()
    source = "runs/ordered-base" if pulse else "runs/incumbent"
    locked = []
    if pursuit:
        origin, locked = pursuit_prefix(a, source)
    best_name = None
    for i in range(a.rounds):
        name = prefix + f"-{i + 1:03d}"
        if pursuit:
            args = pursuit_args(
                a, name, i, source, origin if a.prefix else source, len(locked)
            )
        elif focus:
            if i % 7 == 0:
                fixed_source = source
            args = focus_args(a, name, i, fixed_source)
            locked = (S / fixed_source).read_bytes().splitlines()[: int(args[5])]
            if len(locked) != int(args[5]):
                raise ValueError("指定起点超过了参考按键长度")
        elif a.planner == "hybrid":
            args = [
                "./hybrid",
                name,
                "2",
                str(a.width),
                "10",
                "8",
                str(a.seed + i),
                "3.1",
                ".86",
                ".65",
                ".68",
                ".46",
                ".45",
                "1",
                ".3",
                source,
            ]
        else:
            args = value_args(a, name, i, source)
        print(f"第 {i + 1}/{a.rounds} 轮", " ".join(args))
        row = search_round(a, name, args, i, locked)
        name, seconds = row["run"], row["seconds"]
        if seconds is None:
            row["record"] = record
            print(f"本轮未完赛，保留原纪录 {record:.3f} s")
        else:
            print(f"本轮搜索 {seconds:.3f} s，原纪录 {record:.3f} s")
        if seconds is not None and (a.task == "search" or seconds < record - 0.00001):
            fit_driver(name, repeat, pulse)
            row["verified"] = True
            if seconds < record - 0.00001:
                record = seconds
                best_name = name
                source = name
                print(f"新纪录 {record:.3f} s")
        with (S / (prefix + ".jsonl")).open("a") as log:
            log.write(json.dumps(row) + "\n")
        if a.task == "optimize" and a.target is not None and record <= a.target:
            print(f"已满足本次设定的计时目标 {a.target:.3f} s")
            break
    if a.task == "optimize":
        path = (S / (best_name + ".pt")) if best_name else (PULSE if pulse else FAST)
        print(f"本次最佳 {record:.3f} s，模型位于 {path}")


def sectors(a, w):
    runs = S / "runs"
    if not 1 <= a.workers <= 12:
        raise ValueError("并行进程数应为 1 到 12")
    if a.resume:
        folder = a.resume.resolve()
        if folder.parent != runs.resolve() or not re.fullmatch(
            r"sectors-[0-9-]+", folder.name
        ):
            raise ValueError("请传入启动时打印的 sprint/runs/sectors-... 目录")
        config = json.loads((folder / "run.json").read_text())
        if config.get("version") != 1:
            raise ValueError("本次分段搜索配置不兼容")
        for file in ("teacher", "teacher.dat", "pace.bin"):
            if digest(folder / file) != config["hashes"][file]:
                raise ValueError(f"续训数据校验失败 {file}")
    else:
        folder = runs / ("sectors-" + stamp())
        config = {
            "version": 1,
            "width": a.width,
            "num": a.num,
            "elite": a.elite,
            "start": a.start,
            "seed": a.seed,
        }
    if (
        not 8 <= config["width"] <= 1000
        or not 2 <= config["elite"] <= config["num"] <= 200
    ):
        raise ValueError(
            "宽度范围为 8 到 1000，每段试 2 到 200 条，保留条数在 2 到尝试条数之间"
        )
    if not 0 <= config["start"] <= 6800:
        raise ValueError("起始位置超出范围")
    prepare(w)
    name = "runs/" + folder.name
    if not a.resume:
        folder.mkdir()
        for file, source in [
            ("teacher", runs / "ordered-base"),
            ("teacher.dat", runs / "ordered-base.dat"),
            ("pace.bin", a.value),
        ]:
            shutil.copyfile(source, folder / file)
        config["hashes"] = {
            f: digest(folder / f) for f in ("teacher", "teacher.dat", "pace.bin")
        }
        (folder / "run.json").write_text(json.dumps(config, indent=2))
    print(
        f"继续本次任务可运行 bash kart sectors --resume sprint/{name} --workers {a.workers}",
        flush=True,
    )
    guarded(
        [PY, "-u", "src/relay.py", name, "--workers", str(a.workers)],
        S,
        folder / ("memory-" + stamp() + ".log"),
    )
    result = json.loads((folder / "rank.json").read_text())
    if result["s"] != 7100 or not result["top"][0]["finished"]:
        raise RuntimeError("没有完整的两圈结果")
    b = result["top"][0]
    path = Path(b["file"])
    if path.parent != Path(name) or not re.fullmatch(r"s7100-\d+", path.name):
        raise ValueError("路径校验失败")
    record = verify_files()["pulse"]["seconds"]
    print(f"本次最快完整路线 {b['t']:.3f} 秒，已有模型 {record:.3f} 秒")
    if b["t"] < record - 0.00001:
        fit_driver(str(path), 1, True)
    else:
        print("本次没有刷新纪录，继续保留原模型")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="task", required=True)
    for verb in ["verify", "prepare", "check"]:
        sub.add_parser(verb)
    for verb in ["race", "export", "promote"]:
        d = sub.add_parser(verb)
        if verb == "promote":
            d.add_argument("model", type=Path)
        else:
            d.add_argument("model", type=Path, nargs="?")
        if verb == "promote":
            d.add_argument("--as-ppo", action="store_true")
    d = sub.add_parser("train")
    d.add_argument("minutes", type=float, nargs="?", default=60)
    d.add_argument("--init", type=Path, default=PPO)
    d.add_argument(
        "--workers", type=int, default=max(1, min((os.cpu_count() or 4) // 2, 4))
    )
    d.add_argument("--threads", type=int, default=2)
    d.add_argument("--seed", type=int, default=11)
    d.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    for name in ["search", "optimize"]:
        d = sub.add_parser(name)
        planners = ["pulse", "curve", "value", "hybrid"]
        width_help = "搜索宽度，默认 144"
        if name == "optimize":
            planners.append("pursuit")
            width_help = (
                "搜索宽度，pursuit 默认 254，启用 --energy 时默认 178，其他模式默认 144"
            )
            d.add_argument("rounds", type=int, nargs="?", default=5)
            d.add_argument(
                "--target",
                type=float,
                help="本轮结束时达到指定秒数则提前停止，默认跑完指定轮数",
            )
            d.add_argument(
                "--polish",
                type=int,
                default=0,
                help="每轮搜索后，在冲线前的 394 帧内尝试指定次数的微调",
            )
            start = d.add_mutually_exclusive_group()
            start.add_argument(
                "--from-meter",
                type=int,
                help="按冠军的两圈参考线距离确定前段帧数，pursuit 未指定前段时默认 6500 米",
            )
            start.add_argument(
                "--cut",
                type=int,
                help="仅 pursuit，精确保留前 N 帧按键，与 --from-meter 互斥",
            )
            d.add_argument(
                "--prefix",
                type=Path,
                help="仅 pursuit，每行一个动作编号，默认保留文件的全部按键",
            )
            d.add_argument(
                "--ahead",
                type=int,
                help="仅 pursuit，后段对照冠军按键时偏移的帧数，默认 1",
            )
            d.add_argument(
                "--energy",
                action="store_true",
                help="仅 pursuit，结合存气、小喷和漂移姿态筛选路线，每 8 帧展开 14 条分支",
            )
        else:
            d.set_defaults(rounds=1)
        d.add_argument("--width", type=int, help=width_help)
        d.add_argument(
            "--seed", type=int, help="随机种子，pursuit 默认 501，其他模式默认 11"
        )
        d.add_argument(
            "--planner",
            choices=planners,
            default="pulse" if name == "optimize" else "value",
        )
        d.add_argument("--paired-value", type=Path, help="指定 curve 的第二个评分网络")
        d.add_argument("--value", type=Path, default=DEST / "pace.bin")
    d = sub.add_parser("sectors")
    d.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    d.add_argument("--width", type=int, default=160)
    d.add_argument("--seed", type=int, default=221)
    d.add_argument("--num", type=int, default=16)
    d.add_argument("--elite", type=int, default=4)
    d.add_argument("--from-meter", dest="start", type=int, default=0)
    d.add_argument("--value", type=Path, default=DEST / "pace.bin")
    d.add_argument("--resume", type=Path)
    d = sub.add_parser("fit-value")
    d.add_argument(
        "--paired", action="store_true", help="从当前最快的板车路线学习给四种操作排序"
    )
    d.add_argument(
        "--from-best",
        action="store_true",
        help="从两种最佳板车路线及临近跑法更新评分网络",
    )
    d.add_argument("--seed", type=int, default=81)
    d.add_argument("--batches", type=int, default=128)
    d.add_argument("--epochs", type=int, default=72)
    a = p.parse_args()
    pursuit = getattr(a, "planner", None) == "pursuit"
    energy = getattr(a, "energy", False)
    if energy and not pursuit:
        p.error("--energy 仅适用于 optimize --planner pursuit")
    if a.task in ("search", "optimize"):
        if a.width is None:
            a.width = 178 if energy else 254 if pursuit else 144
        if a.seed is None:
            a.seed = 501 if pursuit else 11
    if pursuit:
        if a.ahead is None:
            a.ahead = 1
        if a.prefix is None and a.cut is None and a.from_meter is None:
            a.from_meter = 6500
    elif a.task == "optimize" and any(
        v is not None for v in (a.prefix, a.cut, a.ahead)
    ):
        p.error("--prefix、--cut 和 --ahead 仅适用于 optimize --planner pursuit")
    torch.set_num_threads(1 if pursuit else 2)
    scores = verify_files()
    if a.task in ("race", "export") and a.model is None:
        a.model = (
            PULSE if scores["pulse"]["seconds"] < scores["fastest"]["seconds"] else FAST
        )
    if a.task == "train":
        train(a)
        return
    w = load_env()
    if a.task in ("verify", "check"):
        verify(w)
    if a.task == "prepare":
        prepare(w)
    if a.task == "sectors":
        sectors(a, w)
    if a.task == "fit-value":
        fit_value(a, w)
    if a.task in ("search", "optimize"):
        search(a, w)
    if a.task in ("race", "export", "promote") and pulse_model(a.model):
        if a.task == "promote" and a.as_ppo:
            raise ValueError("同帧松油模型不能覆盖 PPO 检查点")
        prepare(w, proof_only=True)
        if a.task == "promote":
            update_pulse(a.model, w)
        elif a.task == "export":
            dest = ROOT / "runs" / ("pulse-" + stamp() + ".json")
            dest.parent.mkdir(exist_ok=True)
            pulse_race(a.model, w, dest)
            print(dest)
        else:
            with tempfile.TemporaryDirectory(dir=S / "runs") as folder:
                pulse_race(a.model, w, Path(folder) / "race.json")
        return
    if a.task == "export":
        export(w, a.model)
    if a.task == "race":
        timed(a.model, w)
    if a.task == "promote":
        improve(a.model, w, "ppo" if a.as_ppo else "fastest")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n本次运行已中断，已完成的分段和检查点保留在本机。")
        raise SystemExit(130) from None

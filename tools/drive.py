"""Continue the practice-kart run on a new computer. All training happens locally."""

import argparse
import datetime
import json
import os
import platform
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


def prepare(w):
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
    build = [
        n
        for n in ("trace", "hybrid", "policy")
        if not (S / n).exists()
        or max(
            p.stat().st_mtime
            for p in [*src.glob("*.hpp"), src / (n + ".cpp"), S / "build.sh"]
        )
        > (S / n).stat().st_mtime
    ]
    if build:
        subprocess.run(["bash", "build.sh", *build], cwd=S, check=True)
    subprocess.run([PY, "src/export.py", BASE, "runs/orig.bin"], cwd=S, check=True)

    def trace_to(name, seq):
        (runs / name).write_text("".join(f"{a}\n" for a in seq))
        with (runs / (name + ".dat")).open("w") as f:
            subprocess.run(
                ["./trace", "sim/0.kns", "16", "ppo"],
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
    data = json.loads((DEST / "fastest.actions.json").read_text())
    if data["repeat"] == 2:
        trace_to("incumbent", data["actions"])
    elif data["repeat"] == 1:
        (runs / "incumbent").write_text("".join(f"{a}\n" for a in data["actions"]))
        with (runs / "incumbent.dat").open("w") as f:
            subprocess.run(
                ["./trace", "sim/0.kns", "16", "one"],
                cwd=S,
                stdout=f,
                text=True,
                input=(runs / "incumbent").read_text(),
                check=True,
            )
    else:
        raise ValueError("操作频率不支持")


def search(a, w):
    if not 8 <= a.width <= 1500:
        raise ValueError("width 可选范围 8 到 1500")
    prepare(w)
    name = "runs/candidate-" + stamp()
    args = [
        "./hybrid",
        name,
        "2",
        str(a.width),
        "10",
        "8",
        str(a.seed),
        "3.1",
        ".86",
        ".65",
        ".68",
        ".46",
        ".45",
        "1",
        ".3",
        "runs/incumbent",
    ]
    print("开始搜索", " ".join(args))
    guarded(args, S, S / (name + ".memory"))
    print("搜索结束，开始模仿训练")
    guarded(
        [PY, "-u", "src/distill.py", name, "2", name + ".pt"],
        S,
        S / (name + ".fit-memory"),
    )
    print("双引擎复验通过", S / (name + ".pt"))
    print("仅在确认更快后升级本地记录，可运行 bash kart promote sprint/" + name + ".pt")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="task", required=True)
    for verb in ["verify", "prepare", "check"]:
        sub.add_parser(verb)
    for verb in ["race", "export", "promote"]:
        d = sub.add_parser(verb)
        d.add_argument("model", type=Path, nargs="?", default=FAST)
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
    d = sub.add_parser("search")
    d.add_argument("--width", type=int, default=144)
    d.add_argument("--seed", type=int, default=21)
    a = p.parse_args()
    torch.set_num_threads(2)
    verify_files()
    if a.task == "train":
        train(a)
        return
    w = load_env()
    if a.task in ("verify", "check"):
        verify(w)
    if a.task == "prepare":
        prepare(w)
    if a.task == "search":
        search(a, w)
    if a.task == "export":
        export(w, a.model)
    if a.task == "race":
        timed(a.model, w)
    if a.task == "promote":
        improve(a.model, w, "ppo" if a.as_ppo else "fastest")


if __name__ == "__main__":
    main()

"""Independent policy rollout in C++ and JS followed by the standard Keys-only replay."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from kartsim_gym import fingering, runtime

SPRINT = Path(__file__).resolve().parents[1]
TRACK = "village_R01"


def ordered_file(lines, score, source, sha):
    ticks = []
    actions = []
    pressed = set()
    for i, line in enumerate(lines):
        a, *ev = map(int, line.split())
        actions.append(a)
        assert len(ev) <= 64 and 0 <= a < 96
        edges = []
        for edge in ev:
            key, down = divmod(edge, 2)
            if key not in (0, 1, 2, 3, 4, 5, 8) or (key in pressed) == bool(down):
                raise ValueError(f"invalid edge {key}/{down} at {i}")
            if down:
                pressed.add(key)
            else:
                pressed.remove(key)
            edges.append({"action": key, "down": bool(down)})
        ticks.append({"tick": i, "timeMs": i * 16, "edges": edges})
    assert (
        len(ticks) == score["ticks"]
        and round(score["seconds"] * 1000) == len(ticks) * 16
    )
    record = {
        "format": "kart-ai-live-trajectory-v1",
        "source": source,
        "timing": {"tickMs": 16},
        "conversion": {
            "sourceConfiguration": {
                "track": TRACK,
                "kart": 0,
                "region": "国服",
                "speed": 7,
                "resourceVersion": "p3553",
                "personalNitro": True,
                "startSlot": 0,
            }
        },
        "race": {
            "trackId": TRACK,
            "kart": {"itemId": 0, "name": "练习用卡丁车 V1"},
            "laps": 2,
            "dualBoostAuto": False,
            "dualBoostTaps": score["dual"],
            "tickMs": 16,
            "ticks": len(ticks),
            "raceMs": (len(ticks) - 1) * 16,
            "state": "finished",
            "mode": "个人",
            "speedVersion": "国服",
            "speedTier": "标准",
            "speed": 7,
            "booster": 0,
        },
        "ticks": ticks,
    }
    if source == "training-model":
        record["model"] = {
            "checkpointSha256": sha,
            "trainingSeconds": score["seconds"],
            "finished": True,
        }
    return record, actions


def js_rollout(w, folder, net):
    code = (SPRINT / "src/pulse_driver.ts").read_text()
    entry = folder / "pulse_driver.ts"
    # Resolve public project imports against this machine's own installed client.
    for name in ("kartenv", "kartrl", "action-space", "rail-config"):
        code = code.replace("'./" + name + "'", json.dumps(str(w.client / name)))
    entry.write_text(code)
    bundle = folder / "pulse_driver.mjs"
    (folder / "kart-profiles.json").symlink_to(w.client / "kart-profiles.json")
    w.run("node", "esbuild-bench.mjs", str(entry), str(bundle))
    data = w.run(
        "node", str(bundle), w.track_file(TRACK).name, "practiceV1-param.xml", str(net)
    )
    return json.loads(data.strip().splitlines()[-1])


def evaluate(src, dest, expected=None, teacher=False, workspace=None):
    w = workspace or runtime.workspace((TRACK,), auto_setup=False)
    if not w.upstream.pinned:
        raise RuntimeError("Unexpected simulator version")
    src = Path(src).resolve()
    dest = Path(dest).resolve()
    with TemporaryDirectory(prefix="pulse-", dir=SPRINT / "runs") as tmp:
        folder = Path(tmp)
        raw = folder / "network.bin"
        ev = folder / "ticks.txt"
        if not teacher:
            subprocess.run(
                [sys.executable, "src/export.py", str(src), str(raw)],
                cwd=SPRINT,
                check=True,
            )
        args = [
            "./edgeproof",
            "actions" if teacher else "network",
            str(src if teacher else raw),
            str(ev),
        ]
        info = json.loads(subprocess.check_output(args, cwd=SPRINT, text=True))
        data, actions = ordered_file(
            ev.read_text().splitlines(),
            info,
            "converted-key-edges" if teacher else "training-model",
            sha256(src.read_bytes()).hexdigest(),
        )
        if expected is not None and actions != list(expected):
            raise RuntimeError("Neural driver and guide disagree in the native engine")
        print("native", info, flush=True)
        if not teacher:
            test = js_rollout(w, folder, raw)
            if test["actions"] != actions:
                j = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(actions, test["actions"]))
                        if a != b
                    ),
                    min(len(actions), len(test["actions"])),
                )
                raise ValueError(
                    f"JS disagreement at {j}, counts {len(actions)}, {len(test['actions'])}"
                )
            assert (
                test["done"] == "finished"
                and not test["rescues"]
                and test["ms"] == 16 * len(actions)
                and test["pulses"] == info["pulses"]
            )
            print(
                "JS",
                test["done"],
                len(actions),
                "decisions",
                f"{test['ms'] / 1000:.3f} s",
                flush=True,
            )
        temp = folder / "fingering.json"
        temp.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        result = fingering.replay(temp, w)
        print("replay", result, flush=True)
        if (
            result["dual_boost_auto"]
            or not result["reproduced"]
            or result["events"] != info["events"]
            or result["race_s"] != info["seconds"]
        ):
            raise RuntimeError("Official ordered-input replay failed")
        temp.replace(dest)
        return info, actions


if __name__ == "__main__":
    evaluate(
        sys.argv[1], sys.argv[2], teacher=len(sys.argv) > 3 and sys.argv[3] == "actions"
    )

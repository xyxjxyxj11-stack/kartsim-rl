"""Audit, export or replay measured KartSim inputs.

The 'prepare' and 'replay' commands use a trusted local simulator installation.
File checks alone cannot prove a finish.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import record_scenes
else:
    import record_scenes

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "records"
PIN = "6c631c8ca1c8ad5986823602b1b5da181052a9e4"
ORDER = (2, 3, 0, 1, 4, 5, 8)
MAX_FILE = 8 * 1024 * 1024
FORMAT = "kart-ai-live-trajectory-v1"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    with path.open("rb") as src:
        body = src.read(MAX_FILE + 1)
    require(0 < len(body) <= MAX_FILE, f"{path.name}: empty or too large")
    return body


def sha(body):
    return hashlib.sha256(body).hexdigest()


def catalog(directory=DATA):
    meta = json.loads(read(directory / "index.json"))
    require(
        meta["version"] == 1 and meta["upstream"] == PIN,
        "unsupported index or simulator",
    )
    require(
        (meta["region"], meta["speed"], meta["resource"], meta["start_slot"])
        == ("国服", 7, "p3553", 0),
        "unexpected race settings",
    )
    runs = {}
    for row in meta["runs"]:
        key = row["id"]
        require(
            re.fullmatch("[a-z0-9-]{1,48}", key) and key not in runs,
            "bad or repeated id",
        )
        require(re.fullmatch("[A-Za-z0-9_]{1,64}", row["track"]), f"{key}: bad track")
        require(
            type(row["kart"]) is int and 0 <= row["kart"] <= 65535, f"{key}: bad kart"
        )
        for field in (
            "ticks",
            "tick_ms",
            "finish_ms",
            "events",
            "pulses",
            "boost_taps",
            "gates",
        ):
            require(type(row[field]) is int and row[field] >= 0, f"{key}: bad {field}")
        dt = row["tick_ms"]
        require(
            dt in (8, 16) and 0 < row["finish_ms"] == row["ticks"] * dt <= 600000,
            f"{key}: inconsistent tick count or elapsed time",
        )
        laps = row["laps_ms"]
        require(
            1 <= len(laps) <= 9
            and all(type(t) is int and t > 0 and t % dt == 0 for t in laps)
            and sum(laps) == row["finish_ms"],
            f"{key}: bad lap splits",
        )
        require(row["gates"] > 0, f"{key}: missing gate count")
        for field in ("scene_sha256", "trace_sha256", "actions_sha256", "edges_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", row[field]), f"{key}: bad {field}")
        runs[key] = row
    require(runs, "empty index")
    return meta, runs


def decode(action, previous):
    """Decode the five action heads. A held throttle can be lifted and pressed in one step."""
    require(type(action) is int and 0 <= action < 96, "expected an action in 0..95")
    steer, rest = (action % 3, action // 3) if action < 72 else (3, action - 72)
    flags, throttle = divmod(rest, 3)
    pulse = previous[0] and throttle == 0
    held = (
        throttle == 1 or pulse,
        throttle == 2,
        bool(steer & 1),
        bool(steer & 2),
        bool(flags & 1),
        bool(flags & 2),
        bool(flags & 4),
    )
    changes = [
        2 * key + int(new) for key, old, new in zip(ORDER, previous, held) if old != new
    ]
    return held, pulse, changes


def frames(body, row):
    """Validate the action column and the independent ordered-event stream."""
    key = row["id"]
    require(sha(body) == row["trace_sha256"], f"{key}: trace checksum mismatch")
    lines = body.splitlines()
    require(
        len(lines) == row["ticks"] and body.endswith(b"\n"), f"{key}: truncated trace"
    )
    raw = hashlib.sha256()
    wire = hashlib.sha256()
    previous = (False,) * len(ORDER)
    events = pulses = taps = 0
    output = []
    for i, line in enumerate(lines):
        label = f"{key}, frame {i}"
        require(
            re.fullmatch(rb"(?:0|[1-9][0-9]?)(?: (?:0|[1-9][0-9]?)){0,64}", line),
            f"{label}: invalid row",
        )
        action, *codes = map(int, line.split())
        held, pulse, changes = decode(action, previous)
        prefix = [4, 5] if pulse else []
        if codes != prefix + changes:
            # Only the practice policy has translated, explicitly recorded boost taps.
            require(
                row["kind"] == "practice-policy"
                and not previous[5]
                and codes == prefix + [11, 10] + changes,
                f"{label}: ordered keys disagree",
            )
            taps += 1
        raw.update(f"{action}\n".encode())
        wire.update(("".join(f" {v}" for v in codes) + "\n").encode())
        events += len(codes)
        pulses += int(pulse)
        previous = held
        output.append(
            {
                "tick": i,
                "timeMs": i * row["tick_ms"],
                "edges": [
                    {"action": code // 2, "down": bool(code % 2)} for code in codes
                ],
            }
        )
    require(
        (events, pulses, taps) == (row["events"], row["pulses"], row["boost_taps"]),
        f"{key}: input totals disagree",
    )
    require(
        raw.hexdigest() == row["actions_sha256"]
        and wire.hexdigest() == row["edges_sha256"],
        f"{key}: action or key checksum mismatch",
    )
    return output


def trajectory(row, directory=DATA):
    ticks = frames(read(directory / "inputs" / (row["id"] + ".txt")), row)
    track, kart, dt = row["track"], row["kart"], row["tick_ms"]
    settings = {
        "track": track,
        "kart": kart,
        "region": "国服",
        "speed": 7,
        "resourceVersion": "p3553",
        "personalNitro": True,
        "startSlot": 0,
    }
    race = {
        "trackId": track,
        "kart": {"itemId": kart},
        "laps": len(row["laps_ms"]),
        "dualBoostAuto": False,
        "dualBoostTaps": row["boost_taps"],
        "tickMs": dt,
        "ticks": len(ticks),
        "raceMs": ticks[-1]["timeMs"],
        "state": "finished",
        "mode": "个人",
        "speedVersion": "国服",
        "speedTier": "标准",
        "speed": 7,
        "booster": 0,
    }
    return {
        "format": FORMAT,
        "source": "converted-key-edges",
        "timing": {"tickMs": dt},
        "conversion": {"sourceConfiguration": settings},
        "race": race,
        "ticks": ticks,
    }


def encode(data):
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def compare(expected, supplied):
    """Compare replay inputs, ignoring optional producer annotations."""
    for path in (
        "format",
        "timing.tickMs",
        "race.trackId",
        "race.kart.itemId",
        "race.laps",
    ):
        left, right = expected, supplied
        for part in path.split("."):
            left, right = left[part], right[part]
        require(type(left) is type(right) and left == right, f"{path} differs")
    actual = supplied["conversion"]["sourceConfiguration"]
    for field, value in expected["conversion"]["sourceConfiguration"].items():
        require(
            type(actual[field]) is type(value) and actual[field] == value,
            f"sourceConfiguration.{field} differs",
        )
    race = supplied["race"]
    require(race.get("dualBoostAuto") is False, "dualBoostAuto must be explicitly off")
    for field in ("build", "trainingMap"):
        require(race.get(field) is None, f"unexpected race.{field} in a stock run")
    for field in ("raceMs", "ticks", "tickMs", "speed", "booster", "dualBoostTaps"):
        if field in race:
            require(
                type(race[field]) is int and race[field] == expected["race"][field],
                f"race.{field} differs",
            )
    ticks = supplied["ticks"]
    require(
        isinstance(ticks, list) and len(ticks) == len(expected["ticks"]),
        "frame count differs",
    )
    for i, (a, b) in enumerate(zip(expected["ticks"], ticks)):
        require(
            type(b["tick"]) is int
            and b["tick"] == i
            and type(b["timeMs"]) is int
            and a["timeMs"] == b["timeMs"],
            f"frame {i}: timestamp or index differs",
        )
        require(
            isinstance(b["edges"], list)
            and all(
                type(e["action"]) is int and type(e["down"]) is bool for e in b["edges"]
            )
            and a["edges"] == b["edges"],
            f"frame {i}: ordered keys differ",
        )


def mine_splits(meta, runs, directory=DATA):
    body = read(directory / "mine-splits.csv")
    require(sha(body) == meta["mine_splits_sha256"], "mine splits checksum mismatch")
    old, new = runs["mine-baseline"], runs["mine-1449"]
    for field in ("track", "kart", "tick_ms", "gates", "scene_sha256"):
        require(old[field] == new[field], f"different {field} in mine comparison")
    rows = csv.reader(io.StringIO(body.decode("ascii")))
    require(
        next(rows, []) == ["gate", "baseline_ms", "run_ms"], "invalid splits header"
    )
    result = [(0, 0, 0)]
    for i, fields in enumerate(rows, 1):
        gate, a, b = map(int, fields)
        require(
            gate == i
            and a >= result[-1][1]
            and b >= result[-1][2]
            and a % old["tick_ms"] == b % new["tick_ms"] == 0,
            f"invalid times at gate {i}",
        )
        result.append((gate, a, b))
    require(
        result[-1] == (new["gates"], old["finish_ms"], new["finish_ms"]),
        "gate count or finish differs",
    )
    return result


def clock(ms):
    return f"{ms // 60000}:{ms // 1000 % 60:02}.{ms % 1000:03}"


def scene_name(row):
    suffix = ".page.kns" if row["track"] == "mine_R05" else ".kns"
    return f"{row['track']}-{row['kart']}{suffix}"


def check_scene(path, row):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    require(
        digest.hexdigest() == row["scene_sha256"],
        f"{row['id']}: scene checksum mismatch for {path.name}, see docs/verification.md",
    )


def verify_result(row, result, splits):
    name = row["id"]
    for field in ("finish_ms", "events", "laps_ms"):
        require(result[field] == row[field], f"{name}: replay {field} differs")
    gates = result["gate_ms"]
    require(
        len(gates) == row["gates"] and gates[-1] == row["finish_ms"],
        f"{name}: replay gate count or final crossing differs",
    )
    column = {"mine-baseline": 1, "mine-1449": 2}.get(name)
    if column:
        require(len(gates) == len(splits) - 1, f"{name}: missing mine gates")
        for i, elapsed in enumerate(gates, 1):
            require(elapsed == splits[i][column], f"{name}: replay differs at gate {i}")


def prepare(row, folder, cache, assets):
    name = scene_name(row)
    target = folder / name
    if target.is_symlink() or target.exists():
        check_scene(target, row)
        print(f"OK  {name} (existing)")
        return
    body = record_scenes.build_scene(row, name, cache, assets, PIN)
    require(sha(body) == row["scene_sha256"], f"{name}: freshly built scene differs")
    folder.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        out.write(body)
    check_scene(target, row)
    print(f"OK  {name} (built)")


def replay(row, folder, splits):
    runner = ROOT / "sprint" / "record_replay"
    require(
        runner.is_file(),
        "first run bash kart setup and bash sprint/build.sh record_replay",
    )
    scene = folder / scene_name(row)
    if row["id"] == "practice" and not scene.exists():
        scene = folder / "0.kns"
    require(
        scene.is_file(),
        f"missing {scene}, see docs/verification.md for local scene requirements",
    )
    check_scene(scene, row)
    body = read(DATA / "inputs" / (row["id"] + ".txt"))
    frames(body, row)
    cmd = [
        runner,
        scene,
        row["track"],
        str(row["kart"]),
        str(row["tick_ms"]),
        str(len(row["laps_ms"])),
    ]
    try:
        proc = subprocess.run(
            cmd, input=body, capture_output=True, timeout=60, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{row['id']}: replay timed out") from exc
    require(
        proc.returncode == 0,
        f"{row['id']}: replay failed ({proc.returncode}) {proc.stderr.decode(errors='replace').strip()}",
    )
    result = json.loads(proc.stdout)
    verify_result(row, result, splits)
    print(
        f"OK  {row['id']:16} {clock(result['finish_ms']):>9}  "
        f"{result['events']:5} events  {len(result['gate_ms']):3} gates"
        + (" (all splits match)" if row["track"] == "mine_R05" else "")
    )


def export_file(path, obj):
    payload = encode(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as f:
            f.write(payload)
    except FileExistsError:
        require(
            path.is_file() and not path.is_symlink() and read(path) == payload,
            f"{path}: refusing to overwrite a different file",
        )
    require(read(path) == payload, "export readback differs")


def main():
    meta, runs = catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd")
    verify = cmd.add_parser(
        "verify", help="check the full benchmark without a simulator"
    )
    verify.add_argument(
        "--json", action="store_true", help="print checked metadata as JSON"
    )
    show = cmd.add_parser("splits", help="compare two full mine runs at gate crossings")
    show.add_argument(
        "--every", type=int, default=20, metavar="N", help="show every Nth gate"
    )
    exp = cmd.add_parser("export", help="export one standard ordered-input file")
    exp.add_argument("id", choices=list(runs))
    exp.add_argument(
        "file", nargs="?", type=Path, help="default: runs/ID.fingering.json"
    )
    cmp = cmd.add_parser("compare", help="compare a JSON input with an archived trace")
    cmp.add_argument("id", choices=list(runs))
    cmp.add_argument("file", type=Path)
    play = cmd.add_parser(
        "replay", help="run the compiled native checker on local .kns scenes"
    )
    play.add_argument("id", choices=list(runs), nargs="?", help="default: all runs")
    play.add_argument(
        "--scenes",
        type=Path,
        default=ROOT / "sprint" / "sim",
        help="scene directory (default: sprint/sim)",
    )
    build = cmd.add_parser(
        "prepare", help="build local scenes from existing P3553 resources"
    )
    build.add_argument("id", choices=list(runs), nargs="?", help="default: all runs")
    build.add_argument(
        "--scenes",
        type=Path,
        default=ROOT / "sprint" / "sim",
        help="scene directory (default: sprint/sim)",
    )
    build.add_argument(
        "--cache",
        type=Path,
        default=record_scenes.DEFAULT_CACHE,
        help="kartsim-gym cache directory",
    )
    build.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="directory with stock profiles, tracks and surveys",
    )
    args = parser.parse_args()
    if args.cmd in ("export", "compare"):
        data = trajectory(runs[args.id])
        if args.cmd == "compare":
            compare(data, json.loads(read(args.file)))
            print(f"{args.id}: all {len(data['ticks'])} input frames match")
        else:
            target = args.file or ROOT / "runs" / (args.id + ".fingering.json")
            export_file(target, data)
            print(target)
        return
    splits = mine_splits(meta, runs)
    if args.cmd == "prepare":
        for row in [runs[args.id]] if args.id else runs.values():
            prepare(row, args.scenes, args.cache, args.assets)
        return
    if args.cmd == "replay":
        for row in [runs[args.id]] if args.id else runs.values():
            replay(row, args.scenes, splits)
        return
    if args.cmd == "splits":
        require(args.every > 0, "--every must be positive")
        print(" gate     baseline          run     sector gain     total gain")
        prior = 0
        for gate, a, b in splits:
            if gate % args.every and gate != splits[-1][0]:
                continue
            delta = a - b
            print(
                f"{gate:5}  {clock(a):>11}  {clock(b):>11}  {delta - prior:>+11} ms  {delta:>+10} ms"
            )
            prior = delta
        return
    for row in runs.values():
        trajectory(row)
    if getattr(args, "json", False):
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return
    print("ID               Track          Kart    Time      Step    Frames  Events")
    for k, r in runs.items():
        print(
            f"{k:16} {r['track']:13} {r['kart']:5}  {clock(r['finish_ms']):>9}  "
            f"{r['tick_ms']:2} ms  {r['ticks']:7} {r['events']:7}"
        )
    print(
        f"OK: {len(runs)} traces, {sum(r['ticks'] for r in runs.values()):,} frames, "
        f"{sum(r['events'] for r in runs.values()):,} events, {len(splits) - 1} mine gates. "
        "File checks only. Use 'bash kart records replay' with local scenes for physics."
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
        print(f"records: {exc}", file=sys.stderr)
        sys.exit(1)

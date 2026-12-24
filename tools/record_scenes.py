"""Build reference scenes from an existing trusted KartSim cache and local P3553 assets."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

# Only execute the matching local exporter. No network or package installation.
DUMP = "1305b9b7025cc527e888f430da6963d9399c1de9749cabbd9aaa7f6271741fc0"
DEFAULT_CACHE = Path.home() / ".cache" / "kartsim-gym"


def invoke(command, cwd, resources):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KART_")}
    env["KART_RESOURCE_ROOT"] = str(resources)
    try:
        result = subprocess.run(
            command, cwd=cwd, env=env, capture_output=True, check=False, timeout=120
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{command[0]} timed out preparing a scene") from exc
    if result.returncode:
        msg = result.stderr.decode(errors="replace")[-1400:].strip()
        raise ValueError(f"scene preparation failed ({result.returncode}) {msg}")
    return result.stdout.decode(errors="replace").strip()


def build_scene(row, scene_name, cache, assets, pin):
    """Return the exact native bytes. Only a temporary working folder is writable here."""
    cache = cache.resolve()
    work = cache / ("work-" + pin[:12])
    client = work / "webclone" / "KartSim-src" / "client"
    dump = client / "native-dump.mjs"
    if row["id"] == "practice":
        return (
            Path(__file__).resolve().parents[1] / "sprint" / "sim" / "0.kns"
        ).read_bytes()
    if hashlib.sha256(dump.read_bytes()).hexdigest() != DUMP:
        raise ValueError("native-dump.mjs differs from the reference exporter")
    track = row["track"]
    if not (work / "webclone" / "site" / "__p3553" / "archive-index").is_file():
        raise ValueError("P3553 archive index missing from the local simulator cache")
    with tempfile.TemporaryDirectory(prefix="kart-scenes-") as tmp:
        folder = Path(tmp).resolve()
        for source in (
            dump,
            client / "practiceV1-param.xml",
            assets / "kart-profiles.json",
            assets / (track + "-track.1s"),
            assets / (track + "-track.json"),
        ):
            (folder / source.name).symlink_to(source.resolve(strict=True))
        # Pinned native-dump argument layout. The runner sets the actual input
        # interval separately. No extra equipment, booster or vehicle build.
        args = [
            folder / (track + "-track.1s"),
            folder / "practiceV1-param.xml",
            1,
            42,
            "eval",
            1,
            36000,
            0,
            len(row["laps_ms"]),
            0,
            0,
            0,
            0,
            row["kart"],
        ]
        args += [""] * (36 - len(args))
        args[27:31] = ["0", "0", "7", "国服"]
        native = folder / f"{track}-{row['kart']}.kns"
        node = ["node", "--max-old-space-size=768"]
        line = invoke(
            [
                *node,
                "--preserve-symlinks-main",
                folder / dump.name,
                native,
                *map(str, args),
            ],
            folder,
            work,
        )
        if not all(
            token in line
            for token in ("native=yes", f" kart={row['kart']} ", f" track={track} ")
        ):
            raise ValueError(f"{row['id']}: unsupported or mismatched stock scene")
        if track == "mine_R05":
            stock = cache / ("KartSim-" + pin[:12])
            if invoke(["git", "-C", stock, "rev-parse", "HEAD"], folder, work) != pin:
                raise ValueError("the local KartSim source revision differs")
            # Load the actual client at time zero, retaining its section order.
            entry = Path(__file__).resolve().parent / "mine" / "build.cjs"
            invoke(
                [*node, entry, stock / "client", client / "node_modules", folder],
                folder,
                work,
            )
        return (folder / scene_name).read_bytes()

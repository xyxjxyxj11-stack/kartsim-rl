"""Train a throttle-pulse actor on 82 ordinary observations, using only the local simulation."""

import json
import sys
from pathlib import Path

import torch

import distill as d
from edge_eval import evaluate


def check(path, repeat, expected):
    assert repeat == 1
    model = torch.load(path, weights_only=True, map_location="cpu")
    model["kartsim_gym"]["input_protocol"] = "kart-throttle-pulse-v1"
    model["kartsim_gym"]["stage"] = (
        "PPO + ordered input search + fixed-start behavior cloning"
    )
    torch.save(model, path)
    info, actions = evaluate(path, path.with_suffix(".fingering.json"), expected)
    assert info["seconds"] == model["state"]["best"]
    data = {
        "input_protocol": model["kartsim_gym"]["input_protocol"],
        "track": "village_R01",
        "kart": 0,
        "laps": 2,
        "repeat": 1,
        "actions": actions,
    }
    path.with_suffix(".actions.json").write_text(json.dumps(data, indent=1) + "\n")
    path.with_suffix(".report.json").write_text(json.dumps(info, indent=2) + "\n")


def fit(src, dst):
    # Fallback starts from the original checkpoint. A replay error must still
    # abort the run, even if the optimizer reports a successful fit.
    try:
        d.distill(src, 1, dst, 2600, lr=0.006, validate=check, accelerated=True)
    except d.ImitationError as exc:
        print(f"Retrying with the original Adam training schedule ({exc})", flush=True)
        d.distill(src, 1, dst, 12000, validate=check)


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit(Path(sys.argv[1]), Path(sys.argv[2]))

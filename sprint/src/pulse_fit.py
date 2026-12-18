"""Train a throttle-pulse actor on 82 ordinary observations, using only the local simulation."""

import json
import sys
from pathlib import Path

import distill as d
import torch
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


if __name__ == "__main__":
    torch.set_num_threads(1)
    d.distill(Path(sys.argv[1]), 1, Path(sys.argv[2]), 12000, validate=check)

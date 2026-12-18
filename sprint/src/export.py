import sys
from pathlib import Path

import torch

src = Path(sys.argv[1])
net = torch.load(src, map_location="cpu", weights_only=False)
assert net["args"].get("config_overrides", {}).get("kart", 0) == 0
p = net["policy"]
with open(sys.argv[2], "wb") as f:
    for k in ["obs_mean", "obs_var"] + [
        f"{net}.{i}.{what}"
        for net in ["actor", "critic"]
        for i in [0, 2, 4]
        for what in ["weight", "bias"]
    ]:
        p[k].contiguous().numpy().astype("f").tofile(f)
print(net["state"], net["args"].get("config_overrides"))

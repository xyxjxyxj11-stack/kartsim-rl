# kartsim-rl

[中文说明](docs/README.zh-CN.md) · [训练与调参](docs/training.zh-CN.md) · [Verification](docs/verification.md) · [Releases](https://github.com/xyxjxyxj11-stack/kartsim-rl/releases) · [Contributing](CONTRIBUTING.md)

Train a driving policy in KartSim, search for faster lines, and check whether the recorded key presses reproduce the finish. The project includes a Python trainer, C++ search tools and a benchmark of **10 complete runs across 4 tracks and 9 track–kart combinations**.

The distinction between an action and a key press matters. On the two-lap practice run, the driver released and reapplied the throttle **84 times within a single frame**. Saving only the keys held at the end of each frame loses those inputs.

## Try it with Python

Bash and Python 3.9+ are enough to audit all 78,628 frames, compare the two Mine runs and export a trajectory. These commands use the standard library and work offline after cloning.

```bash
git clone https://github.com/xyxjxyxj11-stack/kartsim-rl.git
cd kartsim-rl
bash kart records
bash kart records splits --every 40
bash kart records export mine-1449
bash kart records compare mine-1449 runs/mine-1449.fingering.json
```

Expect 39,029 key events across the ten runs. The JSON export preserves same-frame ordering. The [release bundle](https://github.com/xyxjxyxj11-stack/kartsim-rl/releases/latest) contains the ten ready-to-use JSON files. Use the simulator checks below to verify physical finishes.

## Where did the Mine run gain time?

Same kart, starting slot, course and 16 ms step. The new run reached gate 109 **1.088 s earlier**. It finished **2.240 s earlier**, a difference of 140 steps over the full lap. The chart subtracts the new crossing time from the baseline at each of the 263 gates.

![Time saved over all 263 Mine gates. The lead grows from 0.416 s at gate 40 to 2.240 s at the finish.](docs/mine-gains.svg)

[Gate-by-gate CSV](records/mine-splits.csv) · [Run settings, lap times and checksums](records/index.json) · [Chart source](tools/mine_chart.py)

## Recorded runs

| Run ID | Track | Kart ID | Laps | Step | Finish |
| --- | --- | ---: | ---: | ---: | ---: |
| `practice` | Highway · `village_R01` | 0 | 2 | 16 ms | **1:35.712** |
| `highway-1449` | Highway · `village_R01` | 1449 | 2 | 16 ms | 1:34.512 |
| `highway-1587` | Highway · `village_R01` | 1587 | 2 | 16 ms | 1:40.368 |
| `beach-1449` | Coast · `beach_R04` | 1449 | 1 | 8 ms | 0:39.480 |
| `beach-1587` | Coast · `beach_R04` | 1587 | 1 | 8 ms | 0:41.336 |
| `wall-1449` | Great Wall · `village_R04` | 1449 | 2 | 8 ms | 1:31.768 |
| `wall-1587` | Great Wall · `village_R04` | 1587 | 2 | 16 ms | 1:43.024 |
| `mine-baseline` | Mine · `mine_R05` | 1449 | 1 | 16 ms | 3:03.984 |
| `mine-1449` | Mine · `mine_R05` | 1449 | 1 | 16 ms | **3:01.744** |
| `carton-reverse` | Highway · `village_R01` | 795 | 2 | 8 ms | 1:16.768 |

These are fixed-start, local measurements. Only the **practice kart** has trainable checkpoints in this release. The other entries are recorded controls. The carton run demonstrates driving backwards while crossing the gates in course order. It is separate from competitive comparisons. No leaderboard status or generalization to unseen starts is claimed.

## Run the policy and check the physics

Use a trusted installation of Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), Node.js and a C++17 toolchain. Setup uses the pinned simulator and Python 3.13 environment, needs network access and downloads upstream dependencies. The full workflow was tested on Apple silicon. Linux and WSL2 are unverified.

```bash
bash kart setup
bash kart race checkpoints/pulse.pt
bash kart verify
bash sprint/build.sh record_replay
bash kart records replay practice
```

The practice policy finishes in **5,982 × 16 ms = 95.712 s**. The native and JavaScript engines agree. The independent replay consumes all 3,382 key events, including 28 explicit nitro taps, with automatic double boost disabled.

To continue PPO training, run `bash kart train 60` with the default `ppo.pt`. For an example of route search and imitation learning, use `bash kart search --width 144`. See the [training guide in Chinese](docs/training.zh-CN.md) for checkpoint formats and tuning.

**Other vehicles and tracks require additional local assets.** See [scene preparation and replay](docs/verification.md#local-scenes) for the required files and the distinction between the training and client grids. The public input audit works without them.

## Project files

- [`sprint/src/`](sprint/src) contains the search, policy fitting and native replay code.
- [`tools/records.py`](tools/records.py) checks controls, converts inputs and compares gate times.
- [`checkpoints/`](checkpoints) holds the practice models and [measured times](checkpoints/scores.json).
- [`records/inputs/`](records/inputs) holds the compact traces. Each row covers one simulation step.

[Changelog](CHANGELOG.md) · [MIT license for original source code](LICENSE) · [Scope and third-party notices](NOTICE.md)

This is an independent offline research project. Game assets, the upstream simulator and recordings are excluded from the repository. Model weights and benchmark data are outside the code license.

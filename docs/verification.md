# How to verify a run

[Overview](../README.md) · [中文说明](README.zh-CN.md) · [Input manifest](../records/index.json)

Run commands from the repository root. A file check answers whether a trace is internally consistent. A replay answers whether its inputs drive the specified local simulator to the reported finish.

| Command | What it checks | Local requirements |
| --- | --- | --- |
| `bash kart records` | Trace hashes, decoded actions, ordered inputs, lap totals and Mine split consistency | Bash and Python 3.9+ |
| `bash kart records compare ID FILE` | Settings, tick numbers, timestamps and ordered key changes in an exported trajectory | Same |
| `bash kart verify` | Practice checkpoint hashes, native and JavaScript policy runs, and independent input replay for `pulse.pt` | Pinned training environment |
| `bash kart records replay ID` | Native input-only finish, clock, lap splits, wall hits, rescues, event count and forward gates | Built checker and matching local scene |

## Reproduce the practice result

```bash
bash kart setup
bash kart verify
bash kart records compare practice checkpoints/pulse.fingering.json
bash sprint/build.sh record_replay
bash kart records replay practice
```

The launcher pins [kartsim-gym at 65e9548](https://github.com/daviddwlee84/kartsim-gym/tree/65e9548a4c1a46f0d2d19cffe46a202bd287a1a8) and enables its strict upstream check. The simulator revision is [KartSim at 6c631c8](https://github.com/kbl13350/KartSim/tree/6c631c8ca1c8ad5986823602b1b5da181052a9e4). Setup installs the locked Python 3.13 environment through uv and prepares `village_R01`. The native build uses C++17 with floating-point contraction and fast math disabled. Use only trusted checkouts and weights.

| Practice V1 checkpoint | Two laps | Purpose |
| --- | ---: | --- |
| `base.pt` | 100.192 s | Initial PPO reference |
| `ppo.pt` | 100.064 s | Default starting point for more PPO training |
| `fastest.pt` | 98.128 s | Distilled policy with the stock action encoding |
| `pulse.pt` | **95.712 s** | Distilled policy with explicit throttle pulses |

The driving network maps 82 observations through two 256-unit layers to five action heads. The best practice run has 5,982 decisions, 123 gate crossings and laps of 48.592 and 47.120 seconds. In the release check, native evaluation, JavaScript evaluation and independent key replay agreed on the finish. Replay consumed 3,382 key changes with automatic double boost off. Use `ppo.pt` for the stock PPO trainer because the two action encodings interpret a held throttle differently.

The other traces cover route search, fixed-start imitation runs and a reverse-driving demonstration. The four `cloned-inputs` rows came from local policy rollouts checked against the selected search inputs. Their weights and private training histories are outside this release. The benchmark measures repetition at one start. It does not measure recovery from disturbances or performance on unseen tracks.

## File format

Each line of [`records/inputs/`](../records/inputs) is one step. The first integer is an action ID in 0–95. The remaining integers are ordered changes, encoded as `2 × key + down` where `down` is 1 for a press and 0 for a release. An action with no following numbers advances time while leaving the keys unchanged.

| Key | Meaning | Release | Press |
| ---: | --- | ---: | ---: |
| 0 | Left | 0 | 1 |
| 1 | Right | 2 | 3 |
| 2 | Throttle | 4 | 5 |
| 3 | Brake or reverse | 6 | 7 |
| 4 | Drift | 8 | 9 |
| 5 | Nitro | 10 | 11 |
| 8 | Overtake | 16 | 17 |

For example, `4 5` in the **event columns** means release and immediately press the throttle. A nitro tap is `11 10`. Ordinary changes follow throttle, brake, left, right, drift, nitro and overtake order. A pulse precedes those changes. The practice export additionally inserts the 28 measured nitro taps. The [decoder](../tools/records.py) checks each tap against the allowed key order and the archived stream hash. The [native runner](../sprint/src/record_replay.cpp) drives only the ordered key changes.

The three input hashes cover the complete ASCII trace, the action column with one LF per step, and the event stream with a leading space per event and one LF per step. Each run also pins its binary scene. These hashes help detect mismatched files. They do not independently authenticate a claimed time.

Use `bash kart records verify --json` to obtain the checked manifest. Export produces [KartSim trajectory v1](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/FINGERING_STANDARD.md) with explicit key changes, a fixed starting slot and no automatic double boost. Repeating an export with identical contents is safe. The exporter refuses to overwrite a different file.

## Timing and gates

The first input occurs at GO, timestamp 0. An input is applied **before** the physics step. A run with `N` rows therefore finishes at `N × tick_ms`. The last input timestamp in `race.raceMs` is `(N − 1) × tick_ms`. For the practice policy these are 95,712 and 95,696 ms respectively. A lead of 2,240 ms in the Mine comparison is 140 steps at 16 ms.

The checker verifies changes of section and lap using forward intersections with the route gates, in traversal order. A section change alone is insufficient. Section identifiers and projected distances can differ between branches. The [Mine CSV](../records/mine-splits.csv) uses the ordinal of each crossing in a complete run. Its times are the ends of the steps in which each crossing occurred. No sectors were spliced together.

```bash
bash kart records splits --every 1
mkdir -p runs
python3 -B tools/mine_chart.py > runs/mine-gains.svg
```

`sector gain` is the change in the lead since the previous displayed row. `total gain` is the baseline time minus the new time at that gate. Both Mine replays must match every gate time. The other eight traces check forward crossings, total count, lap times and finish.

## Local scenes

The default setup supplies the practice environment. To run the other configurations, you need your own compatible P3553 data, stock kart profiles, and an existing trusted kartsim-gym workspace. The extra scene builder runs locally and does not download any resources. You may also point the checker at an existing folder of verified scenes.

The asset directory accepted by `--assets` has this layout. Include only the tracks needed by the selected IDs. Each survey is the track metadata associated with its 1S file.

```text
kart-profiles.json
village_R01-track.1s
village_R01-track.json
village_R04-track.1s
village_R04-track.json
beach_R04-track.1s
beach_R04-track.json
mine_R05-track.1s
mine_R05-track.json
```

The profile catalog must contain the requested stock IDs (1449, 1587 and 795 for the full set). A training-only catalog may omit these IDs. The adapter uses the pinned `native-dump.mjs` and `practiceV1-param.xml` from the local workspace, the P3553 archive index and its rail data. Pass `--cache DIR` to `prepare` if the kartsim-gym cache lives outside `~/.cache/kartsim-gym`. The expected subdirectories are `KartSim-6c631c8ca1c8` and `work-6c631c8ca1c8`. The Mine conversion also needs the pinned source checkout, its client modules and esbuild. Tested with Node.js 26 on Apple silicon.

```bash
# Prepare and check a single case
bash kart records prepare mine-1449 --assets /path/to/local-assets --scenes runs/scenes
bash kart records replay mine-1449 --scenes runs/scenes

# Prepare all nine scenes, then run all ten inputs
bash kart records prepare --assets /path/to/local-assets --scenes runs/scenes
bash kart records replay --scenes runs/scenes
```

The practice run accepts `sprint/sim/0.kns` from setup or `village_R01-0.kns`. Other filenames use `TRACK-KART.kns` except for `mine_R05-1449.page.kns`. A different scene hash causes a stop before simulation. Existing files are checked and preserved.

### Why the grid and the Mine scene matter

The practice policy starts at the trainer reset. The other runs use the client’s slot 0, a 7,000 ms locked countdown and the recorded step length. Generic trainer defaults can change suspension state at GO. Every run uses the P3553 China-region standard speed setting (7), personal nitro and stock equipment.

The Mine training export and the pinned client traverse branches in different orders. The client also evaluates stationary road surfaces at runtime. The [local adapter](../tools/mine) loads the client at time zero and checks stationarity, recreates the stock exporter’s tables as a byte-for-byte control, then serializes the client’s surface values and section order. It preserves the stock vehicle, start and race settings. It reads no recorded driving inputs. Both Mine runs use the resulting scene, and the same SHA-256 is required for both.

During release verification the two Mine finishes also agreed with the local JavaScript clients and recording readback. A separate local 2 ms body check covered 90,872 substeps on the 181.744 s run. Those additional checks used private local tooling and are separate from the published native checker. The repository and release do not include game scenes or recordings.

## Troubleshooting

- **No scene found** — run `bash kart setup` and `bash sprint/build.sh record_replay` for practice. For other cases, use `prepare` first or supply the matching scene directory.
- **Scene checksum mismatch** — check the upstream revision, profiles, survey and resource cache. In particular, the generic Mine training export and the page scene have different hashes.
- **First differing frame** — compare the original tick interval, key order, automatic boost setting and start slot. Holding a key for an entire frame cannot reproduce a release and press inside the same frame.
- **Training after a local promotion** — `bash kart promote` changes the working checkpoints. The regression tests compare against the published snapshot, so run them in a clean checkout when verifying a release.

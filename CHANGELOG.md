# Changelog

## [1.0.0](https://github.com/xyxjxyxj11-stack/kartsim-rl/releases/tag/v1.0.0) · 2026-12-24

### Driving results

- The practice V1 policy improved from 95.904 s to **95.712 s** over two Highway laps, a gain of 12 steps at 16 ms. The policy, action sequence, key export and checkpoint hashes were updated together.
- The Mine run finished in **181.744 s** against a 183.984 s baseline. Both sets of 263 crossing times are available in the [split table](records/mine-splits.csv).
- Added measured inputs for two stock karts on Highway, Coast and Great Wall, and a separate reverse-driving demonstration.

### Reproduction

- Added 10 complete traces across 9 track–kart combinations. A standard-library command audits the action stream, exports ordered JSON inputs and reports the first mismatched frame.
- Added a native replay checker with distinct training and client starts. It checks forward crossings and verifies both Mine runs gate by gate.
- Added a local scene adapter, bilingual documentation, regression tests and a [chart generated from the split table](docs/mine-gains.svg).

### Licensing

The [MIT license](LICENSE) applies to this project's original source code. See [NOTICE.md](NOTICE.md) for data, weights and upstream dependencies.

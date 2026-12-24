# Contributing

[Project overview](README.md) · [Verification guide](docs/verification.md) · [授权范围](NOTICE.md)

A small reproducible mismatch is useful. Good first contributions include an input-order test, a clearer error for a missing scene, a timing comparison on another platform, or a correction to the Chinese or English guides.

## Report a mismatch

Please include the commit, operating system, CPU architecture, Python version, command, run ID and the first differing frame or gate. For simulator failures, add the upstream revision, scene SHA-256, kart ID, step and start slot. An excerpt of the error and the expected value is usually enough. Remove account details and personal file paths.

## Check a change

From the repository root, the following checks use the Python standard library.

```bash
bash kart records
python3 -B -m unittest discover -s tests
bash kart records export mine-1449
bash kart records compare mine-1449 runs/mine-1449.fingering.json
git diff --check
```

For changes to the native runner, follow the [scene instructions](docs/verification.md#local-scenes), rebuild with `bash sprint/build.sh record_replay`, and run the affected ID. For changes to the training or export path, run `bash kart verify` and report what you tested.

## Propose a faster run

Compare complete runs with the same stock kart, track, laps, grid, speed settings and step. Include elapsed time, the two input hashes, lap splits, and replay results from the start. Preserve every same-step transition. Report collisions, rescues and any assistance. Separate policy runs, searched inputs and demonstrations.

A local promotion changes checkpoints only. A benchmark update should also keep the corresponding compact trace, index, gate data, tests, chart and documentation consistent. Report any checks you could not run.

Submit only material that you have permission to share. Original code contributions use the [MIT license](LICENSE). Keep game assets, extracted scenes, simulator binaries, raw training directories, recordings, account identifiers and credentials out of commits and issue attachments. Check [NOTICE.md](NOTICE.md) before contributing data or weights.

## 中文简要说明

欢迎提交可复现的问题、测试、平台兼容性反馈和说明修订。请注明版本、系统、命令、记录 ID、首次出现差异的帧或过门序号。涉及成绩时请保留完整输入，说明车辆、赛道、步长、圈数、起步方式、是否碰墙或复位，以及实际完成的复验。只提交你有权分享的内容，勿上传游戏资源、录像、训练目录、密钥或个人路径。

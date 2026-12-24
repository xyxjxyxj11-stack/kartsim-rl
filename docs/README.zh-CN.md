# kartsim-rl · 跑跑卡丁车离线驾驶研究

[English](../README.md) · [练习车训练与调参](training.zh-CN.md) · [复验方法](verification.md) · [下载指法](https://github.com/xyxjxyxj11-stack/kartsim-rl/releases/latest) · [更新记录](../CHANGELOG.md)

这个项目用 KartSim 训练驾驶策略、搜索更快的走线，再从起点只靠按键把整趟跑完。当前收录 **4 条赛道、9 种赛道与车辆组合、10 趟完整记录**。

练习车 V1 在城镇高速公路两圈跑出 **1:35.712**，比上个公开版本快了 12 帧。矿山支配者用低音炮 V1 跑出 **3:01.744**，比相同设置下的基准跑法快 **2.240 秒**。

## 先试一次

装有 Bash 和 Python 3.9 及以上版本就可以核对全部指法、查看矿山分段、导出和比对 JSON。克隆后这些命令可以离线运行，无需安装模拟器、显卡驱动或机器学习框架。

```bash
git clone https://github.com/xyxjxyxj11-stack/kartsim-rl.git
cd kartsim-rl
bash kart records
bash kart records splits --every 40
bash kart records export mine-1449
bash kart records compare mine-1449 runs/mine-1449.fingering.json
```

第一条检查命令应显示 78,628 帧和 39,029 次按键变化。导出的 `runs/mine-1449.fingering.json` 按顺序保留了每帧的按下和松开。也可以直接下载 [Release 中的 10 份指法](https://github.com/xyxjxyxj11-stack/kartsim-rl/releases/latest)。

## 矿山的 2.240 秒快在哪里

同一辆低音炮 V1、同一起步位、相同的 16 毫秒步长，两趟都从头跑到终点。横轴是依次通过的门，纵轴是旧跑法用时减去新跑法用时。曲线向下表示这一段被追回了一部分时间。

![矿山支配者逐门领先时间，终点领先 2.240 秒](mine-gains.svg)

| 过门序号 | 旧跑法 | 新跑法 | 累计领先 |
| ---: | ---: | ---: | ---: |
| 40 | 0:30.208 | 0:29.792 | 0.416 秒 |
| 109 | 1:23.312 | 1:22.224 | 1.088 秒 |
| 263 | 3:03.984 | 3:01.744 | **2.240 秒** |

[全部 263 次过门时间](../records/mine-splits.csv) · [每圈用时、车辆参数标识与校验值](../records/index.json)

## 实测记录

| 指法 ID | 赛道 | 车辆 | 圈数 | 步长 | 完赛 |
| --- | --- | --- | ---: | ---: | ---: |
| `practice` | 城镇高速公路 | 练习用卡丁车 V1 · 0 | 2 | 16 ms | **1:35.712** |
| `highway-1449` | 城镇高速公路 | 低音炮 V1 · 1449 | 2 | 16 ms | 1:34.512 |
| `highway-1587` | 城镇高速公路 | 疾影 迅 · 1587 | 2 | 16 ms | 1:40.368 |
| `beach-1449` | 滨海大道 | 低音炮 V1 · 1449 | 1 | 8 ms | 0:39.480 |
| `beach-1587` | 滨海大道 | 疾影 迅 · 1587 | 1 | 8 ms | 0:41.336 |
| `wall-1449` | 城镇万里长城 | 低音炮 V1 · 1449 | 2 | 8 ms | 1:31.768 |
| `wall-1587` | 城镇万里长城 | 疾影 迅 · 1587 | 2 | 16 ms | 1:43.024 |
| `mine-baseline` | 矿山支配者 | 低音炮 V1 · 1449 | 1 | 16 ms | 3:03.984 |
| `mine-1449` | 矿山支配者 | 低音炮 V1 · 1449 | 1 | 16 ms | **3:01.744** |
| `carton-reverse` | 城镇高速公路 | 纸箱车 · 795 | 2 | 8 ms | 1:16.768 |

这些时间来自固定起步的本地离线实验。`carton-reverse` 是纸箱车调头后倒着开、按正常赛道顺序过门的演示，单独列出。所有记录均未主张线上排名。不同步长、车辆和起步设置的成绩应分别比较。

## 让模型从起点开一遍

练习车 V1 随仓库提供模型，其余车图组合提供的是完整指法。需要 Git、uv、Node.js 和 C++17 编译器。首次安装会连接上游并建立本地训练环境，已在 Apple 芯片的 Mac 上复验。

```bash
bash kart setup
bash kart race checkpoints/pulse.pt
bash kart verify
bash sprint/build.sh record_replay
bash kart records replay practice
```

`pulse.pt` 以 16 毫秒为一步，两圈共 5,982 步，第一圈 48.592 秒，第二圈 47.120 秒。按键文件从第 0 毫秒记起，最后一帧起始时间为 95.696 秒。加上这帧的 16 毫秒，得到完赛用时 95.712 秒。

这趟有 84 次在同一帧内松油再踩，另有 28 次补进指法的氮气点按。只看帧末哪些键处于按下状态会漏掉这些动作。复验时关闭自动双喷，让原生引擎和 JavaScript 端各自运行模型，再只靠 3,382 次按键变化独立回放。

## 复跑其他车图

`bash kart setup` 只准备练习车所需环境。复跑其他车图组合时，需要自行准备有权使用的 P3553 原厂车辆配置、赛道和测绘信息。文件名与版本见[场景准备说明](verification.md#local-scenes)。把下方路径换成本地目录。

```bash
bash kart records prepare --assets /path/to/local-assets
bash kart records replay
```

工具校验场景摘要，再检查圈时、完赛时间、按键数、过门数、碰墙和复位。矿山还会逐门对齐两趟的全部时间。只有指法和分段文件时，可以运行 `bash kart records` 检查数据一致性，物理复跑需要上面的本地环境。

[继续训练 PPO 和搜索走线](training.zh-CN.md) · [参与贡献](../CONTRIBUTING.md) · [MIT 原创代码许可](../LICENSE) · [授权范围](../NOTICE.md)

本项目独立开展离线研究。未打包游戏客户端、地图、车辆参数或音视频。模型权重与实测数据不在原创代码的 MIT 授权范围内。

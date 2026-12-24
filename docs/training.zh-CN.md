# 练习车 V1 训练、搜索与复验

[项目首页](../README.md) · [中文概览](README.zh-CN.md) · [复验方法](verification.md)

本页命令均在仓库根目录运行。当前发布的 `pulse.pt` 两圈实测 **1:35.712**。

本页训练命令只跑 **练习用卡丁车 V1（practiceV1，kart 0）**，城镇高速公路 `village_R01`，国服标准个人赛，官方起点，两圈。物理步长 16 ms。训练、评估、搜索和回放均在本机执行，无需打开 Codex 或 Claude，也无需大模型 API 密钥。

## 下载与运行

已在 Apple 芯片的 Mac 上验证安装与续训。也可尝试 Linux 或 Windows 的 WSL2 Ubuntu，项目放在 Linux 主目录，这两种系统尚未实机测试。需要 Git、uv、Node.js 和 C++17 编译器。macOS 用 Xcode Command Line Tools。Ubuntu 用 `sudo apt update && sudo apt install -y git build-essential libopenblas-dev`。还未安装 uv 时可按 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) 操作。仓库公开，下载无需登录。

```bash
git clone https://github.com/xyxjxyxj11-stack/kartsim-rl.git
cd kartsim-rl
bash kart setup
bash kart race
```

安装命令会拉取固定版本的训练环境和资源、构建原生引擎，然后用两个引擎核验检查点。首次安装需要网络和可用的上游下载地址。后面进入目录运行 `bash kart train 60` 即可再练约一小时。

### 如何比较成绩

查看 [各模型实测用时](../checkpoints/scores.json) 中的 `pulse.seconds`，单位为秒。这里采用从起点执行的总帧数乘以帧长，按键回放文件内的时间戳从零开始，最后一帧会少 16 毫秒。

本页的模型记录都使用练习车 V1。其他车型的按键记录见[中文概览](README.zh-CN.md)。[社区无改成绩表](https://github.com/AnxietyYoungPoet/AI-Human-KartRider-Records#城镇高速公路) 收录了其他车型，跨车型比较请注明车辆。当前使用的 [KartSim 选车规则](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/client/src/timeattack/ai-run-selection.ts) 要求正数车辆 ID 且排除系统车，练习车 ID 为 0。这里没有线上榜单认证。

## 只想冲纪录

安装好之后运行以下命令。它会在本机试五轮，每轮探索不同的按键和路线，遇到更快的成绩才做模仿训练。全程不需要对话模型或网络 API。默认在单次任务中运行，关掉终端或按 Ctrl+C 会中断任务。

```bash
bash kart optimize 5 --width 144 --seed 11
```

若想继续探索更大范围，把宽度逐步提高到 448，或者换一个 seed。每次会打印最佳模型路径，实验过程保存在 `sprint/runs/`。已有成绩和 GitHub 上的文件不会被自动替换。默认跑完指定轮数。设置 `--target 88.96` 后，本轮结束时若最佳成绩不超过 88.96 秒就会提前停止。这个数字仅用来举例，不能据此判定车辆极限或排名。

### 比较弯道走线

```bash
bash kart optimize 3 --planner curve --width 330 --seed 141
```

`curve` 模式会估算车身到前方 34 米、72 米目标点的距离和速度方向，比较不同的转向、漂移和小喷时机。两个评分网络共同给路线打分。每组 12 个候选中有一个还参考上次最快的驾驶网络。你可以加 `--from-meter 6388` 只重跑最后几个弯，也可以直接从起点开始。首次试用可以把宽度调到 48，速度会快些。

这套方法曾让两圈从 97.280 秒进步到 97.136 秒。按每帧水平速度积分估算，行驶路程从约 7044 米缩短到 7030 米。两次试跑也用了不同的前段路线和加速时机。命令会从当前模型继续搜索，不保证每次都有提升。

### 保留前段按键，重跑最后几个弯

```bash
bash kart optimize 3 --planner pursuit --from-meter 6500 --polish 1000
```

`pursuit` 仅用于 `optimize`。默认保留冠军在前 6500 米的按键，从那里开始尝试更快的跑法。每份结果都从官方起点完整回放，冲线微调也不会改动锁定的按键。未完赛就保留原纪录。

也可以带上另一条路线的前段，每行写一个 0 到 95 的动作编号，无需轨迹文件。只传 `--prefix` 时保留整个文件。`--cut 5741` 精确保留前 5741 帧，和 `--from-meter` 二选一。米数始终按本次起始冠军的两圈参考线换算。`--ahead 1` 表示接续时向前看一帧。

```bash
bash kart optimize 1 --planner pursuit --prefix sprint/runs/anc1 --cut 5741 --ahead 1 --seed 501 --width 254
```

`anc1` 代表本机搜索产生的按键文件，下载仓库后可改成自己的文件路径。没有这类文件时，可以直接用上面的 `--from-meter` 命令。实测从 96.912 秒的冠军出发，固定另一条路线前 5741 帧后跑到了 96.896 秒。更换冠军或前段按键会影响结果。

### 按出弯速度和存气量选择路线

```bash
bash kart optimize 3 --planner pursuit --energy --cut 3122 --seed 83240
```

这条命令保留当前最快模型前 3,122 帧（49.952 秒）的按键，重跑后半程。每隔 8 帧，规划器为每条路线尝试 14 组操作，最多保留 178 条候选路线。它会对照原路线接下来几秒使用氮气、小喷和超越加速的时机，评估进弯时的速度、姿态和存气量。如果两种跑法出弯一样快，能接上下一次加速的那条更有优势。

在 96.528 秒的旧模型上，首轮搜索跑出了 6,031 帧，合计 **96.496 秒**。换成更新的模型时，搜索会从新路线开始。可以用 `--from-meter` 替代 `--cut` 选择起点，或加 `--polish 1000` 微调冲线。两种方式都保留锁定的前段按键。

`--energy` 只适用于 `optimize --planner pursuit`。更快的候选经模仿训练和双引擎复验后，会保存在 `sprint/runs/`。要让下一次训练从它继续，运行终端打印的 `bash kart promote` 命令即可。

### 微调冲线前的按键

```bash
bash kart optimize 1 --planner curve --width 18 --seed 11 --polish 47000
```

`--polish` 后面的数字是每轮最多尝试的按键组合数。程序先完成两圈，再在最后 394 帧内试着换方向、微调漂移和加速时机。每次都沿用完全一致的前段操作，改动后由原版模拟器重新计算后续车况。遇到碰墙、重置或未完赛的候选就放弃。物理步长仍为 16 毫秒，比较同一帧冲线的候选时，会优先保留越过终点线更多的路线。最终记录只认引擎的完整计时。

在 97.136 秒版本上，弯道搜索先跑出 97.104 秒，微调后降到 97.056 秒。最后用新路线训练驾驶网络，分别验证网络驾驶和标准按键回放。这个例子里，驾驶网络在实跑时无需模拟未来或搜索候选路线。

### 只优化后半程

想重点尝试最后一个弯，可以运行 `bash kart optimize 3 --planner curve --from-meter 6750 --width 55 --polish 6000`。程序会保留当前最快路线，再尝试不同的转向和加速时机。冲线微调也会遵守指定起点，并逐帧检查此前的操作是否相同。

```bash
bash kart optimize 7 --from-meter 6388 --width 172 --seed 10871
```

用上次的按键从官方起点开到赛道参考线约 6388 米处，再比较最后一个发卡弯的七种超越加速时机。每七轮共用一条前段路线和同一个随机种子，超越加速位置改变后，控制器仍会根据车况重新选择后续按键。若某条完整路线更快，会训练新权重并验证两圈用时。这里的距离是两圈累计的参考线距离。需要试别的弯可以改 `--from-meter`，`pulse` 和 `curve` 不加它就从发车开始搜索。

### 长时间冲成绩，随时中断再接着跑

`bash kart sectors` 会把两圈分成 28 段。每段默认试 16 条路线，保留 4 条，下一段从各自的历史按键出发。每次模拟都从官方起点重放，试跑时只能操作方向、漂移和加速等按键。打印的预计领先时间包含对速度和存气的估计，最后只看两圈完整完赛的实测用时。

```bash
bash kart sectors --workers 4 --width 160 --num 16 --elite 4 --seed 221
```

程序开始时会打印一条带完整目录名的 `bash kart sectors --resume …` 命令。按 Ctrl+C 可以暂停，再用打印出的命令继续。已完成的分段会保留，中断时还没跑完的那一段会重做。续跑会沿用本次的参考路线、评分网络、搜索宽度和随机种子，可以单独调整 `--workers`。每 5 秒采样一次系统内存，低于 25% 时要求训练进程停止。中间文件仅保存在本机，GitHub 上的权重可用于在新电脑开启新一轮。

只想快速试一下，可运行 `bash kart sectors --from-meter 5950 --workers 2 --width 16 --num 4 --elite 2`，沿用当前模型前 5950 米的按键，重点优化最后几个弯。刷新成绩后会训练一个候选驾驶模型并用两套引擎验证，按终端提示运行 `bash kart promote` 才会替换本机纪录。

## 先看哪个文件

想先看板车跑多快，可以运行 `bash kart race`。要接着冲单次成绩，运行 `bash kart optimize 5`。要了解深度强化学习训练时如何探索、算奖励和更新参数，运行 `bash kart train 60`。

| 文件 | 用途 |
|---|---|
| [checkpoints/pace.bin](../checkpoints/pace.bin) 和 [pace-paired.bin](../checkpoints/pace-paired.bin) | 搜索阶段用于评价候选路线的两个网络。实际驾驶无需加载它们 |
| [checkpoints/ppo.pt](../checkpoints/ppo.pt) | 继续 PPO 训练的默认起点，保留策略、价值网络、归一化统计和原优化器状态 |
| [checkpoints/pulse.pt](../checkpoints/pulse.pt) | 可以在一帧内松油再踩的驾驶策略，用本仓库的启动器运行 |
| [checkpoints/pulse.fingering.json](../checkpoints/pulse.fingering.json) | 同帧松油模型跑出来的标准指法，可在支持该格式的模拟器中回放 |
| [checkpoints/fastest.pt](../checkpoints/fastest.pt) | 使用原版 kartsim-gym 动作编码的最快策略，保留给仅支持原版输入的工具 |
| [checkpoints/base.pt](../checkpoints/base.pt) | 最初通宵训练的 100.192 秒 PPO，供搜索和对照用 |
| [checkpoints/scores.json](../checkpoints/scores.json) | 各模型在训练计时下的实测秒数和控制间隔 |
| [checkpoints/fastest.actions.json](../checkpoints/fastest.actions.json) 和 [pulse.actions.json](../checkpoints/pulse.actions.json) | 分别保存两种动作编码的决策序列，用于检查复现是否逐步一致 |

`bash kart verify` 会先核验 SHA-256，再让四个网络分别在 C++ 和 JS 中从头比赛。驾驶策略只看每步的 82 个状态输入。检查程序在赛后比对动作，模型驾驶时不会读取动作文件。两层 256 单元的 Tanh 网络在这条赛道固定起点做过针对性训练，成绩不代表其他赛道、随机出生点或线上排行。

### 同帧松油再踩

[KartSim 指法标准](https://github.com/kbl13350/KartSim/blob/6c631c8ca1c8ad5986823602b1b5da181052a9e4/FINGERING_STANDARD.md) 允许同一个键在一帧内先松开再按下。原版动作只管帧末按住哪些键。同帧松油模型在已按住油门时把油门组的第 0 项解释为松开并立刻按下，仍然每 16 毫秒只前进一个物理步。因此请用 `bash kart race checkpoints/pulse.pt` 运行它。普通 PPO 训练器会按旧规则解释这个动作，继续 PPO 训练请使用 `ppo.pt`。

验证时先在两个引擎中独立运行网络，再将氮气双喷和松油再踩都写成明确按键。关闭自动双喷后，只靠这些按键从头重放，检查事件总数和实际完赛时间。模型及回放都未改动车辆参数、物理引擎和赛道。

### 为什么在弯道留加速

在同一个起步分支中，原模型在长直道用掉了超越加速。后来把气量留给慢弯，两圈共触发四次。第二圈在相同出弯位置，车速从约 182 km/h 提高到 207 km/h。两套跑法用时从 97.856 秒变成 97.568 秒。搜索也会调整走线和漂移，所以不能把全部提升都归于一个按键。

现在的搜索程序会尝试在不同位置使用超越加速。训练完成后，驾驶网络根据车况决定什么时候按键。只有离线搜索用到了上述距离提示。

### 一次实际优化

在 97.568 秒版本的基础上，用 184,364 条模拟样本更新了路线评估网络。搜索时把上一版跑法作为一条保留路线，其他分支可以在任何时刻试不同的方向和漂移释放时机。有些分支复用策略网络的输出，仍逐帧用真实模拟器计算结果。用时从 97.568 秒降到 97.344 秒，全程 6,084 次驾驶决策，零碰墙。网络结构没有变，改动集中在训练数据、选路和小喷时机。几项改动同时生效，没有单独测量各项贡献。

用 `bash kart optimize 1 --width 375 --seed 121` 可以从当前模型尝试当时的搜索参数。参考路线随模型更新，不能保证再次提速。

### 更快地学会一条新路线

同帧松油模型找到更快路线后，训练器会先把 82 项观测做白化，让输入尺度更接近。先用 Adam 打好基础，再用 L-BFGS 处理少量难以学准的按键。训练结束时把这层变换合并进第一层权重，驾驶时使用原来的观测和网络。若优化未收敛或合并后分类余量不足，程序从原检查点重新用 Adam 训练。回放一旦出现差异，验证仍会失败。

在同一台 Apple 芯片 Mac 上，选三条完整的两圈路线逐条对照。两种方法都学会了所有按键，均通过 C++、JS 和独立按键回放。三次训练连同验证累计用时从 154 秒降到 47 秒。这只衡量学会已有路线的用时，未计入找路线的时间，也不代表 PPO 会同样提速。

## 网络如何决定按什么键

策略网络每次接收 82 个数字，包括当前车速、侧滑角、上一组按键、前方赛道走向和与障碍物的距离。经过两层各 256 个单元的隐藏层，得到 13 个分数。分数分成 5 组，分别决定方向、油门或倒车、漂移、氮气和超越加速。比如方向有 4 种选择，包括同时按住左右键。每组挑一个选项，合计有 96 种动作组合。

PPO 还会训练一个结构相似的价值网络，只输出一个数，估计从当前状态继续开能得到多少累积奖励。最快策略沿用同一驾驶网络结构，先在模拟器中筛选更快的按键序列，再让策略学习这一路遇到的状态应该配哪个动作。每次都从官方起点重新跑两圈，检查实际耗时和全程动作。

在本机直接启动以上命令时，只使用电脑的算力、内存和磁盘。让 Codex 或 Claude 阅读日志、修改程序、分析结果会用到对应服务的额度。无需把模型权重发给聊天模型。

## 两种练法

**继续练 PPO**。用 4 个模拟进程，每个同时跑 32 辆虚拟车。内存紧张时可改为 1 或 2 个进程。

```bash
bash kart train 60 --workers 4 --threads 2 --seed 12
```

每次训练新建一个 `runs/ppo-日期-时间/` 目录，里面有 `best.pt`、`last.pt`、`progress.csv` 和内存采样。短时间内没有有效完赛可能只有最后权重。下次要接着某次结果练，指定具体文件，例如将下方的路径替换为那次的目录。

```bash
bash kart train 60 --init runs/你的训练目录/best.pt
```

上游的 `--init` 会继承网络及归一化统计，启动一个新的 Adam 和采样过程。换机后可以接着优化已有策略，训练随机流不会逐步还原。中途 Ctrl+C 可以停止，已经落盘的检查点可保留。启动器在训练和搜索子进程运行时约每 5 秒检查内存，低于 25% 时要求停止。macOS 读取 memory_pressure，Linux 读取 MemAvailable，WSL 看到的是虚拟机内存。采样无法保证系统总有 25% 的物理内存空闲。

**继续冲单次最快**。先用基准 PPO 提供动作和价值估计，再以本次最快路线为参考，保留多条候选路径。默认每 16 毫秒决策一次。单独的路线评估网络会预测稍后一段路能追回或损失多少距离，辅助筛选按键。搜索后，原网络在新路线的状态与决策上做模仿学习，最后检查真实闭环驾驶结果。

```bash
bash kart search --width 144 --seed 21
bash kart search --width 448 --seed 24
bash kart optimize 5 --width 658 --seed 31
```

首次搜索会在本地编译并提取赛车线。宽度越大通常越慢，换一个 seed 可以探索不同路径。候选模型在 `sprint/runs/experiment-*.pt`。每次运行会打印完整文件名。即使新模型没跑快，也不会覆盖已有模型。

`optimize` 默认使用同帧松油模型，指定 `--planner value` 切回原版动作编码。`search` 默认试跑原版动作，可用 `bash kart search --planner pulse --width 144 --seed 21` 单独训练一个同帧松油候选模型。每套动作规则分别保留最佳成绩。`race` 和 `export` 不加文件名时会选两者中计时更快的模型。

### 再训练路线评估网络

要用最快的模型继续优化评分网络，运行以下命令。

```bash
bash kart fit-value --from-best --batches 128 --epochs 72
```

程序先重跑两种动作规格的最快板车，从同帧松油路线选出不同位置，每一批试 48 个可选状态。给同一个入弯状态换几种操作，各自向前模拟约 0.4 至 1.9 秒，比较跑了多远、是否碰墙以及出弯的余力。训练时留出连续的样本块评估预测误差。完成后会打印一条 `bash kart optimize 3 --value …` 命令，用新网络搜索并比较整个赛程。评分网络只负责选路线，单独训练它不会替换驾驶权重。


`bash kart fit-value` 会从基准 PPO 和一条固定板车路线采样，模拟不同的漂移、转向与加速，记录接下来约 0.5 到 2.6 秒的进度，训练一个 96 输入、两层 192 单元、单输出的网络。这个网络只在离线搜索时使用。命令会打印试用新网络的完整路径。第一次可用 `bash kart fit-value --batches 12 --epochs 5` 快速测试流程，再使用默认参数进行正式训练。新网络要用完整比赛才能判断是否更快。

`checkpoints/pace.bin` 保存本次搜索的评估网络，`checkpoints/value-reference.actions.json` 是用于比较的固定动作序列。若想对照原先的 32 毫秒决策方案，使用 `bash kart search --planner hybrid` 即可。

### 让网络练习比较四种操作

```bash
bash kart fit-value --paired --batches 128 --epochs 72
```

同样的入弯位置、速度和剩余氮气，向左多打几帧会更快吗？程序从当前最快路线取一个起始状态，尝试四种不同操作，每种再模拟 120 个物理步，也就是 1.92 秒。每批最多有 12 组这样的比较。若某个候选在开始比较前已经撞墙或偏离过远，整组会被排除。

程序按照起始位置所在的连续 80 帧区段划分训练、验证和测试数据。同一区段的题目不会横跨这三份数据。训练用两两排序损失，还会限制打分与原网络的偏差。验证集负责挑选轮次，原权重也参与比较。测试集最后只用来评估选出的网络。报告中的 `hit_pct` 是选中四个候选中进度最高者的百分比，`regret_m` 是所选方案落后最佳方案的平均等效进度，越小越好。这里的进度包含对碰墙的扣分。

完成后会打印一条带 `--paired-value` 的命令。给两次 `bash kart optimize 1 --planner curve` 指定相同的 `--seed` 和 `--width`，一次用默认评分网络，一次加上新文件，就可以用完整两圈比较这次训练的效果。测试仍限于同一张地图。新评分网络只保存在本地，实际驾驶模型依然只看每帧的车况。

## 看成绩、导出指法、保留新纪录

```bash
bash kart race
bash kart race checkpoints/ppo.pt
bash kart export
```

导出的标准指法写到 `runs/`。导出后使用记录的真实按键重新回放，检查全部事件、自动双喷关闭和完赛时间。网页计时从首帧的 0 开始，比训练计时少 0.016 秒，比较成绩时请统一口径。

确认新纪录后，运行 `bash kart promote 路径/best.pt` 更新本机最快模型。若要单独替换用于 PPO 的权重，运行 `bash kart promote 路径/best.pt --as-ppo`。程序会复验两种引擎的结果，只接受更快的同规则完赛车次。本地晋级只更新 `checkpoints/`。发布新基准前，请按[贡献说明](../CONTRIBUTING.md)同步检查 `records/` 中对应的记录、清单和回归测试。不要上传整个游戏目录、虚拟环境、训练日志或任何密钥。只加载自己信任的 PT 权重。

## 版本与来源

- [kartsim-gym](https://github.com/daviddwlee84/kartsim-gym/tree/65e9548a4c1a46f0d2d19cffe46a202bd287a1a8) 使用提交 `65e9548`，用 uv.lock 安装 Python 3.13 和 torch。
- [KartSim](https://github.com/kbl13350/KartSim/tree/6c631c8ca1c8ad5986823602b1b5da181052a9e4) 使用提交 `6c631c8`，由训练环境安装到本机。游戏资源、卡丁车参数、模拟器源码和二进制均未打包进本仓库。
- 训练入口见 [tools/drive.py](../tools/drive.py)，逐帧搜索见 [sprint/src/sector.cpp](../sprint/src/sector.cpp)，辅助网络训练见 [sprint/src/learn_value.py](../sprint/src/learn_value.py)，模仿训练见 [sprint/src/distill.py](../sprint/src/distill.py)。上游未经本项目改动。项目只用于离线研究。

# M5 本地四麻南场数据集

数据来自本地 `Game` 的四家自我对弈。每次轮到某一座位且至少有两个合法动作，就记录这个座位当时能看到的局面。整场结束后才填写终局标签。程序不联网，不读取实战侧栏、屏幕、账号、牌谱或实战记录。段位收益和 PT 不进入数据。

## 低负载续跑

研究环境安装项目的 `research` 依赖和 `requirements-model.txt` 后，可按整场续跑。以下命令只操作本地数据，不启动侧栏、训练或实战客户端。

```powershell
$python = ".\.venv-research\Scripts\python.exe"
& $python scripts/build_dataset.py --root data/research/v1 --first-seed 10000 --seeds 512 --policy mortal --low-impact --stop-file reports/m5.pause
```

低负载模式只使用一个进程，把该进程及其模型线程限制在一个允许的逻辑处理器上，并降低进程优先级。不能确认这些限制时直接退出。默认以该逻辑处理器平均 12% 的 CPU 时间为目标，24 个逻辑处理器的机器折合整机约 0.5%。这是按 CPU 时间计算的平均值，模型加载、单次推理或写文件期间可能出现瞬时峰值。程序不修改全局电源设置。

如需提速，在上述命令末尾加 `--core-percent 48` 或 `--core-percent 84`。对于 24 个逻辑处理器，分别折合整机约 2% 和 3.5%。参数只对本次进程有效，省略时仍使用安静档。

每次决策之间按实际消耗的 CPU 时间安排等待，新生成的半庄之间至少休息 2 秒。检测到整机 CPU 使用率达到 60% 时暂停，低于 45% 再继续。标准错误流定期显示当前进度、进程号和平均占用。最后的标准输出仍是可复核的 JSON 摘要。

按 **Ctrl+C** 或在另一窗口创建停止标记即可中断，已完整落盘的场次会保留。停止标记只供主动运行的命令读取，不会安排下次运行。

```powershell
New-Item -ItemType File -Path reports/m5.pause
```

确认要恢复时，移除自己创建的 `reports/m5.pause`，重新执行原命令。已经存在的文件由程序逐场验证，范围包含已完成和待补齐的种子。完整区间跑完后，保留标准输出的 JSON 文件做[整批审计及重放](audit.md)。

### 双进程提速

机器空闲时可以把连续范围分成两段，分别在两个终端跑一个低优先级进程。下例从种子 10000 到 10511，适合前面约 200 场已有文件的情况。两个终端都在项目目录中执行，各用一个允许的逻辑处理器，共用停止标记。CPU 编号从 0 开始，仅在该编号可用时运行。每个进程都单独执行忙时暂停和限速，24 线程机器上的整机平均合计目标约为 7%，实际占用还会受休息和前台任务影响。

```powershell
# 终端一
.\.venv-research\Scripts\python.exe scripts/build_dataset.py --policy mortal --first-seed 10000 --seeds 366 --low-impact --core-percent 84 --cpu-id 0 --stop-file reports/m5.pause
# 终端二
.\.venv-research\Scripts\python.exe scripts/build_dataset.py --policy mortal --first-seed 10366 --seeds 146 --low-impact --core-percent 84 --cpu-id 2 --stop-file reports/m5.pause
```

两段均结束后，再按 512 场完整区间运行一次获取总摘要。正常应得到 `created = 0`、`reused = 512`。不要相加两个区间的 SHA-256。当有进程被中断时，完整区间命令会自动补齐未写入的场次。

## 快速验证

在项目根目录运行。默认使用规则策略，只需项目的基础依赖。下面用 7 个连续种子检查三个分区，再执行同一命令可以验证续跑。

```powershell
.\.venv\Scripts\python.exe scripts/build_dataset.py --root data/research/smoke --first-seed 0 --seeds 7 --workers 2
.\.venv\Scripts\python.exe -m pytest tests/test_research_dataset.py -q -m "not model"
```

使用已通过[本地模型校验](model.md)的 Mortal v3 时，可以在同一目录重用相同的种子。模型缺失、校验失败或对局中发生策略回退都会终止当前采样并返回非零退出码。不会把规则策略的动作记在 Mortal 名下。

```powershell
.\.venv\Scripts\python.exe scripts/build_dataset.py --root data/research/smoke --policy mortal --first-seed 0 --seeds 1
```

| 参数 | 取值与默认值 |
|---|---|
| `--root` | 默认 `data/research/v1`，位于 Git 已忽略的 `data/` 下。每项正式实验建议单独建目录。 |
| `--policy` | `rules` 为默认值，也可指定 `mortal`。同一场四家采用相同策略。 |
| `--first-seed` | 默认 0。整个连续区间须在无符号 64 位范围内。 |
| `--seeds` | 连续种子数，默认 1。每个种子每种策略恰好一场。 |
| `--workers` | 默认 1。不同进程并行生成不同场次，Mortal 每个进程单独占用模型内存。 |
| `--low-impact` | 启用单核低优先级运行，只允许一个进程。 |
| `--core-percent` | 低负载模式下单核平均 CPU 时间目标，默认 12，可选 1 到 90 之间的整数。 |
| `--cpu-id` | 可选，仅限低负载模式。从进程已获准使用的逻辑处理器中选一个，默认用首个。 |
| `--stop-file` | 可选的停止标记路径。低负载模式启动前和运行中均会检查。 |

标准输出是本次请求范围的 JSON 摘要。`games` 包含 `created` 个新场次和 `reused` 个已核对场次。`samples` 统计非强制决策，`splits` 分别列出各分区的场数和决策数。一次调用的 `sha256` 按种子升序拼接每场的 32 字节摘要后再计算 SHA-256，进程数与断点位置不影响顺序。

## 切分、去重与恢复

每场独立保存为 `<root>/<split>/<policy>-<20 位十进制种子>.json.gz`。先计算 ASCII 文本 `quehun/m5/<不补零的种子>` 的 SHA-256，取前 8 字节的大端无符号整数对 10 取余。

| 余数 | 分区 | 用途 |
|---|---|---|
| 0 至 7 | `train` | 拟合 |
| 8 | `validation` | 选模型和调参 |
| 9 | `test` | 方案冻结后再评估 |

种子 0 至 6 中，3 属于测试集、6 属于验证集，其余属于训练集。分区比例是长期目标，小样本可能缺少某个分区。所有座位、所有局和所有策略的同一个种子始终在同一分区。统计独立样本量时按种子分组，同局的几百条决策高度相关。

生成器先在内存中完成一场并校验，再将同目录下的临时文件同步到磁盘，通过硬链接一次性发布为正式文件。请选择支持硬链接的本地文件系统，例如 NTFS。已存在的场次要先核对内容、版本和策略指纹，核对通过才跳过。意外断电留下的 `.tmp` 不会被加载。中断后按原参数重跑即可。损坏文件、校验失败或版本冲突会明确报错，并保留已有文件。需要更换生成版本时请使用新目录。

## Python 读写接口

```python
from pathlib import Path

from quehun.research.dataset import (
    build_dataset,
    iter_games,
    iter_samples,
    load_game,
    split_for_seed,
    validate_input,
    visible_input,
)

root = Path("data/research/smoke")
report = build_dataset(root, first_seed=0, seeds=7, policy="rules")
assert split_for_seed(3) == "test"
for row in iter_samples(root, "train", policy="rules"):
    state = row["input"]
    validate_input(state)
    chosen = state["actions"][row["label"]["action"]]
    break

game = next(iter_games(root, "validation", policy="rules"))
assert game["meta"]["seed"] == 6
checked = load_game(root / "validation" / "rules-00000000000000000006.json.gz")
assert checked["sha256"] == game["sha256"]
```

`visible_input(obs)` 只接受当前座位的 `SeatObservation`，可在离线评测时直接使用。调用方应先跳过只有一个合法动作的观察。`validate_input(state)` 通过时返回 `None`，遇到未知字段、牌张冲突、切牌位置或鸣牌结构错误时抛出 `ValueError`。可行动作由引擎判定，加载检查不重演牌山。

`iter_games` 和 `iter_samples` 以单场为单位加载并严格校验。省略 `policy` 时按策略和种子顺序读取该分区的全部场次。训练程序应显式选择来源，只将 `input` 传给编码器。种子能复现牌山，不能作训练特征。

## v1 字段约定

最外层包含 `meta`、`samples` 和 `sha256`。元数据保留格式版本、模拟器来源与规则、策略、种子、分区、四家各自的决策数、依赖版本、对局及策略代码指纹与 Mortal 动作模型摘要。每条样本只含 `input` 和 `label`。

| 输入字段 | 含义 |
|---|---|
| `seat` | 绝对起始座位 0 至 3，用于同分顺位。以下四座数组都按本人、下家、对家、上家排列。 |
| `seat_wind`、`round_wind`、`kyoku` | 自风、场风使用 `E S W N`，局号 1 至 4。保留南场规则下实际发生的延长局。 |
| `honba`、`kyotaku`、`remaining`、`scores` | 本场数、供托棒数、余牌张数、四家当前总点数。 |
| `hand`、`drawn` | 本人的暗手牌，摸牌放在末尾。无摸牌时 `drawn` 为 `null`。数牌如 `1m`、`2p`、`3s`，赤五如 `5pr`，字牌为 `E S W N P F C`。 |
| `indicators`、`rivers`、`melds` | 已翻开的宝牌指示牌、按顺序记录的各家河牌、各家已公开的面子。河牌含 `tile`、`called`、`riichi`。面子含 `type` 和 `tiles`。计算可见数量时跳过河里已被鸣走的牌。 |
| `riichi`、`riichi_accepted`、`declaring` | 各家已宣言、各家已成立、本人正在选择立直宣言牌。前两项是布尔数组，最后一项是布尔值。 |
| `last_discard` | 当前舍牌响应窗的相对来源座位 `seat` 和来牌 `tile`，其他情况为 `null`。 |
| `actions` | 与引擎合法动作列表逐项对应，保留重复同牌的物理位置和顺序。 |

动作含 `type`、`tile`、`consumed`、`slot`、`tsumogiri`。切牌 `dahai` 用从 0 开始的手牌位置区分同牌，`tsumogiri` 标记摸切。非切牌动作的 `slot` 为 `null`。吃碰杠包括 `chi`、`pon`、`daiminkan`、`ankan` 和 `kakan`，保留参与组合的实际牌面。加杠的 `consumed` 描述原来的碰牌。鸣牌后受食替限制的位置不会出现在合法切牌中。其余类型为 `reach`、`tsumo`、`ron`、`ryukyoku` 和 `none`，分别表示立直、自摸、荣和、九种九牌和过。

标签 `action` 是实际选择在 `actions` 中的 0 基位置，`rank` 是本人终局顺位 1 至 4，`score` 是本人含供托结算的终局总点数。同分时以起始座位排序。样本没有未选动作的反事实结果。训练时不能把未选动作统一标为失败，也不能把同局终局结果当作每次切牌的独立收益。

每场摘要只计算 `meta` 和 `samples`。编码采用 UTF-8、JSON 键排序、无多余空白和标准 ASCII 转义。读取时核对摘要、规范编码、文件位置、可见牌数量、动作位置、四家决策数、总点数和顺位。摘要用于发现意外损坏，不能替代对数据来源的信任。

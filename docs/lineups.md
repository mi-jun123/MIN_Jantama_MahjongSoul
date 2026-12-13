# M5 混合阵容数据

这批本地四人南场模拟补充不同打牌习惯同桌时的局面。首批 [v1 对局](handoff.md)中，每场四人使用同一策略。混合桌改为四种策略各占一席，按同一种子轮换起始座位。全程只读取行动座位的 `SeatObservation`。不读取实桌截图、账号、私有牌谱或真实对局记录。

## 数据范围与分区

- 使用独立目录 `data/research/variety-v1`，连续种子 20000 到 20255，共 256 个，和首批的 10000 到 10511 没有重叠。每个种子对应 `mix0`、`mix1`、`mix2`、`mix3` 各一场，共 1,024 个半庄。
- [阵容定义](../src/quehun/research/lineups.py)中，策略名最后的数字是 Mortal 的绝对起始座位。对每个种子，按 ASCII 字符串 `quehun/lineup/v1/<十进制种子>` 取 SHA-256，前 8 字节按大端无符号数对 6 取余，从其余三家的六种排列中选一种。从 Mortal 起依次向右轮转，保持其他三家的相对顺序。轮换只改变起始席位，后续打牌可能让局数、进程和最终分数分叉。
- 沿用[整场切分](dataset.md#切分去重与恢复)。同一种子的四种轮换都在同一分区。每个种子的四场是相关观测，置信区间和样本量按种子分组。做配对分析时，先检查四个阵容都存在，并且各含相同的种子范围。

### 2026-12-13 重放结果

| 分区 | 半庄 | 去重种子 | 四家非强制决策 |
| --- | ---: | ---: | ---: |
| 训练 | 832 | 208 | 473,938 |
| 验证 | 108 | 27 | 61,110 |
| 测试 | 84 | 21 | 47,185 |
| 合计 | 1,024 | 256 | 582,233 |

全量重放与四份生成摘要逐项相符。四个座位轮换的种子集合逐分区相同，与首批使用相同的 Mortal 权重。整批内容 SHA-256 为 `39ee06eab3b1953d10786035f27c329882821289b88d5621188b8434d45fa89a`。这批保留原始可见输入，尚未批量生成新的特征缓存。

## 四种策略分别提供什么

| 角色 | 决策方式 | 使用边界 |
| --- | --- | --- |
| `mortal` | 已校验的本机 Mortal v3 对合法动作排序 | 这一席可作模仿学习的示范。权重缺失或推理回退时整场作废 |
| `rules` | 现有规则策略，考虑向听、有效张数、宝牌和部分立直防守 | 保留为可复核的对照 |
| `caller` | 积极吃碰，有役牌刻子或可走断幺九时，检查食替限制并要求降向听。碰役牌时允许保持向听 | 用于补充副露和鸣后舍牌，役种判断是启发式估计 |
| `closed` | 保留门清，跳过吃碰，以向听和有效张数优先，保留宝牌和现物用作取舍 | 用于补充门清推进、追立和对攻局面 |

后两家均优先和牌，能立直时优先宣言，随后只在引擎给出的合法牌中选择。两种风格都没有主动开杠策略。独立评测用的 `safe` 对手未参与生成。这些策略是模拟对手，不能据此推断真实雀杰玩家的风格分布。

## 示范动作筛选

`mix0` 等标记描述整桌阵容。每场包含四家决策。若将整张混合桌的动作都视为 Mortal 示范，会把另外三家的打牌习惯一并学进去。下面的代码只返回训练分区中 Mortal 自己的观察与标签。

```python
from quehun.research.dataset import VARIETY_ROOT, iter_games
from quehun.research.lineups import MIXED, lineup


def mortal_examples():
    for policy in MIXED:
        for game in iter_games(VARIETY_ROOT, "train", policy=policy):
            roles = lineup(policy, game["meta"]["seed"])
            for row in game["samples"]:
                if roles[row["input"]["seat"]] == "mortal":
                    yield row["input"], row["label"]
```

种子、阵容和角色只用于分组与选择样本，不进入模型特征。标签沿用实际动作下标、本座终局顺位和终局点数。未执行动作没有对应的反事实标签。以其他角色训练时应单列来源和评测结果。混合桌没有额外的放铳、役满或段位收益标签。

## 生成和校验

以下以 `mix0` 为例。另三组只替换 `--policy`。每组将完整标准输出保存到本地独立的 JSON 文件。已有文件先核验后复用，调整并行度参见[限速与恢复](dataset.md#并行提速)。不把四路低优先级进程的单核目标当作整机占用率。

```powershell
$python = ".\.venv-research\Scripts\python.exe"
& $python scripts/build_dataset.py --root data/research/variety-v1 --policy mix0 --first-seed 20000 --seeds 256 --low-impact --cpu-ids 0 2 4 6 --core-percent 84 --stop-file reports/m5.pause
```

四组都完成、目录稳定后，按 [M5 审计流程](audit.md)同时提供四份摘要。正式报告如已存在，复验时更换新报告文件名或省略 `--output`。

```powershell
& $python scripts/audit_dataset.py --root data/research/variety-v1 --replay --low-impact --cpu-ids 0 2 4 6 --core-percent 84 --stop-file reports/m5.pause --expect-run reports/m5-variety-mix0.json --expect-run reports/m5-variety-mix1.json --expect-run reports/m5-variety-mix2.json --expect-run reports/m5-variety-mix3.json --output reports/m5-variety-audit.json
```

核对 `replay` 和 `matched_runs` 均为真，四个阵容各 256 场、全体 1,024 场且恰好 256 个不同种子。四组的模型指纹应相同，代码指纹额外覆盖 `research/lineups.py`。旧版 `rules` 和 `mortal` 的文件格式和指纹算法不变。原始数据、运行报告和缓存均仅保存于本机。

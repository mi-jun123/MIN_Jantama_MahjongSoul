# M5 离线特征缓存

同一场对局的向听、进张、宝牌和鸣牌后舍牌等特征只需计算一次。缓存复用[既有编码器](features.md)，只读取[本地模拟对局](dataset.md)。不会调用模型、训练网络、修改原始对局或更换侧栏策略。

## 生成和续跑

安装研究环境的 `research` 依赖和项目固定版本的 NumPy。等采样结束后，先做[全量重放审计](audit.md)，包括与各策略的完整生成摘要核对。在项目根目录执行以下命令，报告路径按实际保存位置填写。

```powershell
$python = ".\.venv-research\Scripts\python.exe"
& $python scripts/cache_features.py --split train --policy mortal --audit reports/m5-audit-verified.json --stop-file reports/m5.pause
```

- 必须指定单个分区 `train` 或 `validation` 和单个策略 `rules`、`mortal` 或 [`mix0` 到 `mix3`](lineups.md)。工具不接受测试分区。不同分区或策略分次运行。混合阵容按场缓存四家，作为示范使用时另行筛选 Mortal 座位。
- `--root` 默认 `data/research/v1`。独立的 `--cache-dir` 默认 `data/research/cache-v1`。文件名为 `<split>/<policy>-<20 位种子>.npz`。两个根目录不能相互包含，缓存需要支持硬链接的本地文件系统。
- 提供 `--audit` 时先核对报告版本、重放与完整采样摘要匹配状态，再逐场核对本次分区和策略的来源、场数、决策总数与聚合摘要。全部通过后才开始写缓存。写入时再次核对每一场来源摘要，结束时检查原始文件清单有无变化。可省略该选项做小样本验证，此时 `matched_audit` 为 `false`。
- 默认按[单核低优先级](dataset.md)运行，选择第一个允许的逻辑核，单核 CPU 时间目标为 12%。可用 `--cpu-id` 指定允许的核，或用 `--core-percent` 调整目标。编码过程中按决策检查负载和中止请求。按 Ctrl+C 或创建指定停止文件后，已完成场次保留。移除自己创建的停止文件，再用原命令续跑。
- 每场先写临时文件，回读核对后以硬链接一次性发布。已存在的场次经验证后直接复用。文件损坏、缓存版本或来源变动会中止，已有文件保持原样。更新编码器或更换数据批次时，使用另一个缓存目录。不要把原始对局、缓存和报告提交到 Git。

### 可选并行提速

机器允许使用多个逻辑核时，可用 `--cpu-ids` 指定至少两个互不重复的编号，每个编号对应一个低优先级工作进程。它与 `--cpu-id` 互斥。下例选择四个逻辑核，每核 CPU 时间目标为 84%。在 24 个逻辑核的机器上，四个工作进程的目标合计约占整机 14%，实际值随磁盘、其他任务和各场决策数量而变化。

```powershell
& $python scripts/cache_features.py --split train --policy mortal --audit reports/m5-audit-verified.json --cpu-ids 0 2 4 6 --core-percent 84 --stop-file reports/m5.pause
```

前置审计核对与后续缓存生成或复用都按场分配。工作进程独立读取对局，进程间只传递路径、摘要和计数。主进程按种子顺序汇总，先完成的缓存可能先落盘。中断后可使用不同的并行度或切回单进程续跑，完整场次按文件逐个复核。

命令的标准输出汇总场数、创建和复用数量、决策与合法动作行数。`source_sha256` 应与审计报告中 `splits[split].policies[policy].sha256` 相同。`sha256` 按种子升序拼接每场缓存的 32 字节内容摘要后计算 SHA-256。摘要用于发现意外变更，不能证明数据发布者身份。

## 读取缓存

```python
from quehun.research.cache import iter_cached_games

game = next(iter_cached_games(split="train", policy="mortal"))
i = 0
start, end = game.offsets[i : i + 2]
state = game.states[i]
legal_actions = game.actions[start:end]
chosen = game.choice[i]
assert 0 <= chosen < len(legal_actions)
observed_rank, observed_score = game.rank[i], game.score[i]
```

`iter_cached_games` 按种子升序返回单场的只读数组。仍需保留原始数据，读取时逐场复核来源和标签，省去反复运行编码器的开销。设一场有 N 次非强制决策和 A 行合法动作。

| 字段 | 形状和类型 | 使用方式 |
|---|---|---|
| `states` | N × 640，float32 | 仅含当时本人可见的局面 |
| `actions` | A × 128，float32 | 每个决策的合法动作按引擎顺序连续存储，保留同牌不同位置 |
| `offsets` | N + 1，int32 | 首项 0，末项 A，第 i 次决策取左闭右开区间 |
| `choice` | N，int32 | 在该决策合法动作区间内从 0 开始的选择位置 |
| `rank`、`score` | 各 N，int32 | 本人终局顺位和点数，仅为已选动作的观察标签 |

只有 `states` 和 `actions` 用作模型输入，其他字段分别用于切片与监督。不可给未选动作补上失败标签。文件另存来源元信息、缓存和特征版本、编码代码及依赖指纹和内容摘要，这些校验信息不会传给编码器或随上述数组返回。格式使用纯数值 NumPy 数组，禁用 pickle。读取时检查字段、数据类型、形状、有限数值范围、动作偏移、标签和摘要。

# M5 本地数据审计

完成一批[本地采样](dataset.md)并等采样进程退出后，在项目根目录运行。审计逐场读取数据，不改写样本，也不调用 Mortal。

```powershell
$python = ".\.venv-research\Scripts\python.exe"
& $python scripts/audit_dataset.py --root data/research/v1 --replay --low-impact --stop-file reports/m5.pause --output reports/m5-audit-v1.json
```

正式验收时，每种策略再传入一次 `--expect-run`，指定该策略完整种子区间的生成摘要。生成摘要是 `scripts/build_dataset.py` 的 JSON 标准输出。调速试跑或仅覆盖尾部的摘要不能代替它。若之前没有保存，按完整原参数续跑，确认没有新增场次后保留标准输出。

```powershell
& $python scripts/audit_dataset.py --root data/research/v1 --replay --low-impact --core-percent 84 --stop-file reports/m5.pause --expect-run reports/m5-rules-10000-128.log --expect-run reports/m5-mortal-day.json --output reports/m5-audit-verified.json
```

- 省略 `--output` 时只向标准输出打印 JSON。指定文件时，请选数据目录以外、尚不存在的本地 `.json` 文件。程序完成全部检查后通过硬链接一次性发布，目标文件系统需支持硬链接。已有报告不会被覆盖。
- `--low-impact` 使用项目的 `research` 依赖，单进程、单逻辑核、低优先级，默认目标为单核平均 12%。可以用 `--core-percent` 在 1 到 90 之间调整。系统繁忙时暂停。文件读取和解压期间瞬时占用可能高于目标。
- 中断可按 Ctrl+C，或在另一个窗口执行 `New-Item -ItemType File -Path reports/m5.pause`。标记放在数据目录之外。下次主动运行前移除自己创建的标记。审计从头开始，退出码 0 表示完成，2 表示参数、读写或校验错误，130 表示中断。

## 检查范围

1. 根目录只接受 `train`、`validation`、`test` 分区。允许部分分区缺失，整个数据集至少需要一场。临时文件、子目录、链接和散落文件都会中止审计。开始和结束时比较文件清单、文件标识、大小及修改时间。审计期间请保持目录静止。
2. 每场经 `dataset.load_game` 核对规范编码、摘要、分区、文件名、可见牌面、动作和终局标签。相同策略与种子的组合必须唯一。不同策略可以在同一分区使用相同种子。不同种子的整场可见输入序列完全相同，即使改过标签也会报错。所有场次应使用相同 Python 与 RiichiEnv 版本，同一策略还须保持生成代码、依赖和模型指纹一致。
3. 加 `--replay` 后，按种子初始化本地 `Game`，每个非强制决策逐项核对当前座位可见的信息与有序合法动作，再执行记录中的选择。最后核对是否完整结束、决策是否恰好用完，以及四家的点数和同分顺位。重放验证记录能否复现，无法证明某个模型当时确实选择了该动作。
4. 加 `--expect-run` 后，每个策略须覆盖自己的完整连续范围。核对起始种子、范围、来源、版本、各分区场数与决策数、整批内容摘要，拒绝遗漏、替换、多余场次或未列明的策略。新增与复用场数只能检查两者相加是否吻合，单看最终文件无法还原生成过程。请独立保存原始摘要。

## 阅读报告

顶层是整个数据集，`policies` 按策略汇总，`splits` 按分区汇总，`splits.test.policies.mortal` 等项提供交叉统计。各组使用相同字段，空组保留零计数。测试分区也只报告结构、覆盖和完整性，不列出样本、种子值、选中动作或标签分布。

| 字段 | 如何理解 |
| --- | --- |
| `games`、`unique_seeds` | 完整场数和去重种子数。比较两个策略时，同一牌山只计一次独立种子。 |
| `samples`、`decisions_by_seat` | 非强制决策总数及按绝对座位 0 至 3 排列的计数。 |
| `windows` | 按局面区分摸牌后、应答、吃碰后出牌、立直宣言后出牌四类窗口，依次为 `draw`、`response`、`after_call`、`declaration_discard`。零计数键省略。 |
| `sha256` | 在组内按规范文件名排序，将每场内容摘要的 32 字节依次拼接后计算 SHA-256。移动根目录、改变目录枚举顺序或启用重放都不改变该值。 |

顶层 `audit_version` 标识报告格式。`sources` 记录各策略的来源、规则、依赖版本与代码和模型指纹。v1 的代码指纹覆盖对局和策略文件，数据投影与记录逻辑需另记 Git 版本。`replay` 和 `matched_runs` 分别表示已按记录重放和已核对完整采样摘要。省略采样摘要时只能确认目录中现有文件是否自洽，无法发现整场遗漏。

### 训练分区的选择机会

`training_coverage` 只汇总训练分区，按策略统计哪些动作有机会被选择。`decisions_by_offer` 统计提供某类动作的决策数，`games_by_offer` 统计至少出现过一次该类动作的整场数。同一时刻有三种吃法只算一次吃牌机会，同时可碰则另外算一次碰牌机会。各类不能直接相加，也不能据此判断模型实际鸣牌或和牌的比例。

`discard_choices_by_riichi_opponents` 的四项分别对应 0、1、2、3 家对手已宣言立直。只有可切牌中至少有两种不同牌码的决策才计入。普通五和赤五分开，同一张牌的不同实体位置合并。该项可用于判断训练中遇到立直威胁的覆盖量。

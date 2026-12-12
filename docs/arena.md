# M7 本地配对对弈

在项目根目录运行。评测只使用本地四人南场，每名玩家只收到本座的 `SeatObservation`。评测程序不训练模型、不修改实战侧栏，也不发布策略。

## 先验证流程

下面的配对命令不需要模型。每个种子轮换四个起始座位，基准与候选各打四个半庄。两个进程独立对弈，主进程保存结果。

```powershell
.\.venv\Scripts\python.exe scripts/run_arena.py --candidate safe --baseline rules --opponents rules --first-seed 1 --seeds 1 --workers 2
.\.venv\Scripts\python.exe scripts/run_arena.py --self-play --candidate safe --seed-list 41 42
.\.venv\Scripts\python.exe -m pytest -q tests/test_research_arena.py
```

同一半庄的四家各自新建策略实例。自我对弈让同一种策略坐满四个座位，再轮换记录的本人视角。确定性策略在同一种子下可能完全重现同一桌。此时均顺 2.5、场均净点 0 属于一致性检查，不能由此判断策略强弱。

## 用固定对手比较候选

| 参数 | 用途 |
|---|---|
| `--candidate rules` 或 `--candidate mortal` | 测试现有策略。Mortal 需要[已校验的本地权重](model.md)。 |
| `--candidate-model PATH` | 通过 `load_contender(Path)` 加载已固化的本地候选权重，与 `--candidate` 二选一。 |
| `--pool train --opponents rules mortal` | 固定规则组和 Mortal 组，各组的三个对手使用同一策略，分开报告。 |
| `--pool holdout --opponents safe` | 独立的保守对手组。优先和牌，保持门清，遇立直优先选择对立直家安全的牌，再比较向听数。 |
| `--seed-list 7 11` | 明确指定不重复的无符号 64 位种子。连续范围则用 `--first-seed` 和 `--seeds`。 |
| `--workers N` | 默认 1。加大进程数会同时增加 CPU 和独立模型副本的内存占用。 |

下列命令假定已经准备好 `models/trial.npz`。示例分别使用 M5 划分中属于验证集和测试集的少量种子。正式比较应先冻结候选和样本计划，再使用未参与开发的种子与留出对手。程序隔离对手组，种子与实际训练集是否重合仍需按训练记录核对。

```powershell
.\.venv\Scripts\python.exe scripts/run_arena.py --candidate-model models/trial.npz --baseline rules --pool train --opponents rules mortal --seed-list 5100 5103 --workers 2 --output reports/trial-dev.json
.\.venv\Scripts\python.exe scripts/run_arena.py --candidate-model models/trial.npz --baseline rules --pool holdout --opponents safe --seed-list 5108 5122 --workers 2 --output reports/trial-holdout.json
```

## 断点与复现

默认报告位于 `reports/arena-<池名>-<实验编号前12位>.json`，同目录同名的 `.sqlite3` 是断点库。每个完整半庄单独提交，未完成的半庄不保留。中断后重跑相同命令即可，可调整 `--workers`。如果更改了种子、策略、权重或关键代码，默认会生成新的实验编号。使用指定文件名时须换一个输出路径，以免混用断点。

报告记录种子、对手、策略版本、关键代码和权重的 SHA-256 及依赖版本。断点库另存单场座位、顺位、净点数、局数、放铳统计，不保存起手牌、牌山、摸打事件或完整牌谱。模型失败、非法动作和检测到的策略降级都会终止评测。

## 读懂结果

每个对手组分别给出 `baseline`、`candidate` 及 `candidate_minus_baseline`。所有差值均为候选减基准。

| 字段 | 单位与解释 |
|---|---|
| `mean_place` | 平均终局顺位，越低越好。同点时按初始座位顺序排名。 |
| `fourth_rate`、`first_rate` | 半庄四位率和一位率，以 0 至 1 的比例记录。差值乘以 100 得到百分点。 |
| `mean_net_points` | 场均终局点数减去初始 25,000 点。 |
| `mean_deal_ins` | 场均放铳局数，一炮多响计一局。 |
| `mean_deal_in_loss` | 仅汇总本人放铳局的结算净减少，再除以全部半庄数。含当局已支付的立直棒，未放铳半庄记 0。 |

`paired_bootstrap_95` 对每个指标的配对差值给出 95% 百分位区间。先求同一种子下四个座位的平均差，再按整组种子有放回抽样 2,000 次，随机种子固定为 17。独立种子不足 30 时只显示描述统计，区间为 `null`。达到 30 也不能保证精度。相同种子固定起始随机条件，吃碰、连庄或提前结束会让后续牌局分叉。

## 接入其他策略

Python 接口使用 `Policy(name, factory, version, pool="train")`。工厂不接收参数，每次返回全新的单座对象，`choose(obs)` 返回 `obs.legal_actions()` 的整数下标。自定义策略应保持确定性，代码或配置改变时更新版本。多进程下工厂应当可以从模块顶层导入。

```python
from quehun.research.arena import policy, run_arena

if __name__ == "__main__":
    report = run_arena(
        [41, 42],
        candidate=policy("safe"),
        baseline=policy("rules"),
        opponents=[policy("rules")],
        workers=2,
    )
    print(report["groups"]["rules"]["candidate_minus_baseline"])
```

# 研究进度与复现 · 2026-12-13

当前仅在离线研究环境推进 M5。M4 由项目负责人安排，段位分、目标权重、排序及实战侧栏保持原样。没有定时任务，采样和验证仅在手动启动的进程中运行。

## 保存的进度

- **M3**　`d04ae5c` 接入本机 Mortal v3，`ec6c92a` 修复直接打开文件时共享按钮失效。非研究回归 783 项通过，77 项研究测试未包含在该次运行。10 个本地半庄核对了 5,143 个模型动作，全部合法。原侧栏已经过用户连续实桌初验，新版只完成[受控验证](field-test.md)。启动用项目根目录的 `live.cmd`，刷新旧页并重新共享。
- **M5**　从夜间中断前的 317 个半庄续跑。目标为规则策略 128 场、Mortal 512 场，两批都从种子 10000 开始，同一种子跨策略仍在同一分区。正式数据仅保存在本机 `data/research/v1`。参见[采样与限速](dataset.md)及[逐场重放与验收](audit.md)。
- **M6**　[特征编码](features.md)已实现。研究环境 `.venv-research` 独立于侧栏，Python 3.11，PyTorch 2.10.0+cu128 已通过 GPU 张量检查。尚未训练新模型，原神经网络权重未替换。
- **M7**　[配对对弈与断点记录](arena.md)已实现。仅做了临时目录的流程测试。真实候选加载、正式配对和强化学习均未进行。

## 复现与后续顺序

1. 在项目根目录核对 Git 和本地依赖。先复用已落盘的完整场次，执行原范围可校验已有文件并补齐缺口。并行结束顺序不保证连续，不能仅按文件数推算下一个种子。默认以低占用运行。需要提速时可参考[分段命令](dataset.md#双进程提速)。

```powershell
$python = ".\.venv-research\Scripts\python.exe"
& $python -m pip check
& $python scripts/build_dataset.py --root data/research/v1 --first-seed 10000 --seeds 128 --policy rules --low-impact --stop-file reports/m5.pause
& $python scripts/build_dataset.py --root data/research/v1 --first-seed 10000 --seeds 512 --policy mortal --low-impact --stop-file reports/m5.pause
```

2. 保存两次命令的完整 JSON 标准输出，按[审计说明](audit.md)传入两份生成摘要并开启重放。验证同一整场不跨训练、验证和测试分区，确认合法动作下标、可见信息和复现摘要。原始本地生成记录不入 Git。
3. 离线训练动作选择与顺位、点数预测基线。只给实际采取的动作标注终局结果。以验证集检查四位风险校准和延迟，冻结候选后再看测试集。不要将未选动作当成已知失败。
4. 实现 `quehun.research.contender.load_contender(path)`，再用独立种子做四座轮换、固定对手与留出对手评测。报告差异和区间，不修改 M4 或自动替换侧栏模型。最后补跑全量回归。

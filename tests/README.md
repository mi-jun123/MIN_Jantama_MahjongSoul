# 测试与复现

[项目首页](../README.md) · [本次实测](../docs/field-test.md) · [迭代计划](../docs/roadmap.md)

## 一次跑全

在项目根目录完成 `setup.cmd`，再用 PowerShell 执行以下命令。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e ".[dev]"
& $python -m pip check
& $python scripts/setup_vision.py --check
& $python scripts/setup_model.py --check
& $python -m ruff check .
& $python -m ruff format --check .
& $python -m pytest -q -rs --tb=short
```

浏览器测试按可用情况选择 Playwright Chromium、本机 Chrome 或 Edge。缺少浏览器可执行 `& $python -m playwright install chromium`。缺少可选模型、识别包或浏览器时相关测试可能跳过。发布验收要核对实际运行范围和跳过原因。只测核心逻辑时可运行 `& $python -m pytest -q -m "not browser and not model and not vision and not slow"`。

## 修改后先跑什么

| 变更 | 针对性测试 | 核心失败场景 |
| --- | --- | --- |
| 规则和事件 | [test_game.py](test_game.py) · [test_visible_events.py](test_visible_events.py) | 信息泄露、漏摸、重复摸、跨局残留、立直与鸣牌、杠后补牌、流局、供托 |
| 本地建议 | [test_coach.py](test_coach.py) · [test_mortal.py](test_mortal.py) · [test_mortal_inference.py](test_mortal_inference.py) | 赤五、被鸣走的牌、立直后通过的牌、非法动作、权重损坏、缺模型、双重降级 |
| 实战侧栏 | [test_hand.py](test_hand.py) · [test_vision.py](test_vision.py) · [test_live.py](test_live.py) | 重复实体牌、特殊牌形、起手张数、抬牌、缺口、低置信度、无效文件、跨站请求 |
| 侧栏 Mortal | [特征和掩码](test_mortal_snapshot.py) · [服务](test_live_mortal.py) · [控制器](test_live_engine.py) · [浏览器](test_live_mortal_browser.py) | 真权重与规则切换、立直二次选择、赤五、过牌、旧结果晚到、超时、缺模型、关停与重启 |
| 局况与役种 | [计分台](test_scoreboard.py) · [普通荣和](test_open_yaku.py) · [侧栏启动](test_live_start.py) | 模糊分数留空、局号和余牌、鸣牌后无役、风位歧义、直接打开文件 |
| 吃碰与立直 | [test_call_plan.py](test_call_plan.py) · [test_calls.py](test_calls.py) · [test_call_winds.py](test_call_winds.py) · [test_reach.py](test_reach.py) | 预判、动作约束、赤五、振听、食替、连风、客风、追立、无役和本人副露缺失 |
| 桌面识别 | [test_table_vision.py](test_table_vision.py) · [test_prompts.py](test_prompts.py) · [test_winds.py](test_winds.py) | 遮罩、按钮、弱高亮、风位、方向与河牌末张不一致 |
| 实时动作 | [test_live_actions.py](test_live_actions.py) · [test_live_plan.py](test_live_plan.py) · [test_live_river.py](test_live_river.py) · [test_live_call_entry.py](test_live_call_entry.py) | 双帧确认、旧缺口恢复、多个新增格、提示撤回、和牌优先、校正与来牌去重 |
| 侧栏稳定性 | [test_live_buttons.py](test_live_buttons.py) · [test_live_layout.py](test_live_layout.py) · [test_live_flicker.py](test_live_flicker.py) · [test_live_suspend.py](test_live_suspend.py) | 置顶窗口按钮位移、重复绘制、选牌焦点、取消校正和关闭浮窗后旧提示 |
| 网页和置顶 | [test_browser.py](test_browser.py) · [test_live_browser.py](test_live_browser.py) | 整场真人界面、触屏与键盘、录入校正、置顶移回、迟到响应、冻结、断线和恢复 |
| 服务和启动 | [test_api.py](test_api.py) · [test_launcher.py](test_launcher.py) | 双击、旧版本、错误回滚、刷新续局、轮换座位、离线安装、脚本复用端口 |
| 结算和研究记录 | [test_ranking.py](test_ranking.py) · [test_field.py](test_field.py) | 同点、负分、向上取整、星级、场长分组、PT 空值与零、删除确认、CSV、无对外请求 |
| 评测脚本 | [test_evaluation.py](test_evaluation.py) · [test_bench_vision.py](test_bench_vision.py) | 缺失座位、混合引擎、区间重采样、错位牌列、标签格式及来源核验 |
| M5 数据与运行资源 | [生成](test_research_dataset.py) · [限速](test_research_pace.py) · [审计](test_research_audit.py) | 跨分区、暗牌泄露、立直后非法鸣牌、损坏文件、版本冲突、忙时暂停、缺场、重算摘要后伪造动作或结算 |
| 离线特征准备 | [编码](test_research_features.py) · [缓存](test_research_cache.py) | 同牌不同位置、赤五、鸣后食替、特征越界、动作和标签错位、审计不匹配、测试分区隔离和断点恢复 |
| 多进程提速 | [并行流程](test_research_parallel.py) | 处理器重复或越界、中途中止、完整场次保留、串并行生成与审计摘要、缓存内容一致性 |
| 混合桌与示范筛选 | [阵容](test_research_lineups.py) · [缓存加载](test_research_pilot_data.py) · [覆盖](test_research_diagnostics.py) | 混入非教师座位、分区错用、分组重复计数、筛选后动作错位和标签不匹配 |
| 训练前模型审查 | [损失](test_research_network.py) · [对照](test_research_controls.py) · [指标](test_research_metrics.py) | 未选动作的结局不受损失约束、掩码和补齐、点数单位、并列打分和概率校准 |
| 动作与公开时序 | [同码副本](test_research_action_probe.py) · [同输入反例](test_research_feature_probe.py) · [立直时序](test_research_timing_probe.py) | 错合并赤牌、手切和摸切，丢失立直先后及副露归属，错误套用他家的通过牌 |
| 单步换牌 | [分支](test_research_branch_probe.py) · [命令行](test_research_pilot_cli.py) | 决策时点对齐、教师选择变化、原动作无法复现、读取留出集、停止文件和串并行差异 |

## 进阶验证

神经网络审查在独立的 `.venv-research` 中进行。需要 `.[dev,pilot]`、`requirements-model.txt` 和可选的本机 Mortal 权重。按[复现说明](../docs/pilot.md#只读复现)执行。运行研究测试可用 `& .\.venv-research\Scripts\python.exe -m pytest -q -rs (Get-ChildItem tests -Filter 'test_research_*.py').FullName`。普通侧栏环境不安装 PyTorch 时会跳过依赖它的测试。

- `& $python scripts/check_events.py --first-seed 0 --games 60` 用四个本地座位的增量事件还原手牌。与引擎不一致时直接报出种子、座位和操作时点。
- `& $python scripts/check_calls.py --seeds 150 --first-seed 0 --steps 145` 核对吃碰后的食替与所有候选舍牌。
- `& $python scripts/check_reactions.py --seeds 250 --first-seed 0 --steps 145` 在引擎副本执行建议的吃碰组合和后续舍牌。改用 `--seeds 4 --steps 2000` 检查南场。可加 `--output reports/reactions.json` 写出摘要。
- `& $python scripts/bench_model.py --help` 查看真实推理及编码压力测试参数。动作输出和模型前向时延分别验收。
- `& $python scripts/check_live_mortal.py --first-seed 1 --games 10` 以原生模型推进本地整场，把各决策当时可见的画面信息投影给侧栏，核对动作合法性、动作码分歧和模型耗时。此项不含图像识别或实战胜率评估。
- `& $python scripts/bench_scoreboard.py reports/vision-research --widths 1440 720 512` 复测本地已有公开样图。脚本不下载图片，缺图时不能复现相同样本数。
- 运行策略对照时固定种子组、试验版本、PT 配置及对手，命令见[实测方案](../docs/field-test.md)。模型意外降级会终止评测。
- 对真实共享行为的最终检验使用允许辅助的测试牌桌。逐项检查初始 13 张、摸入第 14 张、悬停、手切与摸切、鸣牌后的较短手牌、窗口缩放、停止共享、重开和网络超时。不要把浏览器模拟流当作实际游戏连接证明。

## 本地图像回归

[默认牌面清单](fixtures/vision/default/verified.csv) 和 [猫咪牌面清单](fixtures/vision/cat/verified.csv) 记录公开来源、标注及校验值，不含图片或私人样本。将清单复制到本地样本目录并按 `filename` 放入可使用的对应图像，再执行命令。脚本只读取本地文件，不联网。下载内容可能随来源变化，哈希不符应暂停比较。

```powershell
& $python scripts/bench_vision.py reports/vision-research/samples --verify-sha256 --width 1440 --top 0.72 --repeat 3 --output reports/default.json
& $python scripts/bench_vision.py reports/vision-research/cat-samples --image-root reports/vision-research --verify-sha256 --width 1440 --top 0.72 --repeat 3 --output reports/cat.json
```

桌面测试使用[公开来源清单](fixtures/vision/table/sources.csv)。按清单的相对路径准备本地图片。缺少额外风位图片时可省略 `--extra`。

```powershell
& $python scripts/bench_rivers.py reports/vision-research/samples --widths 0 720 960 1280 1440 1920
& $python scripts/bench_indicators.py reports/vision-research
& $python scripts/bench_riichi_marks.py reports/vision-research
& $python scripts/bench_melds.py reports/vision-research
& $python scripts/bench_prompts.py reports/vision-research
& $python scripts/bench_winds.py reports/vision-research --extra
```

`hand` 为按屏幕顺序记录的立牌，`draw` 为单独摸入牌，可空。`0` 表示赤五，`1z` 至 `7z` 依次为东南西北白发中。两列同时为空表示不应出建议的负例。报告分别统计整手完全匹配、应该给出建议时的覆盖、错误建议和静态帧处理耗时。一次截图重复计时不增加样本量。更新用例时先保存最小合成复现，不提交用户实战截图。

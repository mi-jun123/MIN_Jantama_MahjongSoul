# 本地推理与验证

[返回项目首页](../README.md)

本地四麻南场通过两个可选 ONNX 文件提供出牌排序和对手听牌估计。安装后，模型在本机 CPU 执行。服务启动与游玩过程中均不下载模型，不上传对局或手牌。未安装动作模型时仍可选用规则策略。

## 安装

在项目根目录、已经安装项目依赖的 Python 3.11 或 3.12 虚拟环境中执行。示例使用 Windows PowerShell。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\.venv\Scripts\python.exe scripts/setup_model.py
.\.venv\Scripts\python.exe scripts/setup_model.py --check
```

初次下载约 49.45 MB。默认存放于项目的 `models/`，可用环境变量 `QUEHUN_MODEL_DIR` 指向另一个目录。安装脚本支持 `--policy-only` 单独处理动作模型。加 `--check` 只校验，不联网。运行时若已缓存模型，更新文件后请重启服务并新开一场。

下载脚本固定到 [hhim8826/mortal3-b40c192 的具体版本](https://huggingface.co/hhim8826/mortal3-b40c192/tree/7784a9deddf63df03f023474116f715850d3c7a0)。每个文件均先核对大小及 SHA-256，再替换目标文件。加载时再次校验。若选择手动下载，保留表中的文件名并执行上述校验命令。

| 模型 | 字节 | SHA-256 |
|---|---:|---|
| `mortal.onnx` | 45,437,193 | `ce6c44cb25f9381cb31065a035556df2ea5e86107b44151a8eff8c266e40971e` |
| `tenpai.onnx` | 4,013,332 | `50893ddca230bd90c678086bc8e3b9fe229492b5c9f15fe8145149464b8c1cea` |

## 如何理解模型建议

- **动作排序**　[第三方模型说明](https://huggingface.co/hhim8826/mortal3-b40c192)将训练来源列为天凤凤凰桌四人麻将。它尚未针对雀魂金之间或个人段位校准。Q 值仅用于当前局面的候选排序，不能据此声称有多少和牌率、放铳率或预期段位分。
- **听牌估计**　按下家、对家、上家顺序给出估计。模型还输出三家各自及任意一家对 34 种牌的等待概率。听牌、等某张牌、能荣和、选择荣和是不同事件。未见的高危牌仍需结合牌河和立直情况判断。听牌模型缺失或未通过校验时，动作模型依然可以使用。
- **缺少可比证据时**　无段位收益重排或役满偏置。牌效、现物和潜在役满由单独的可见信息分析生成。当前版本不以模型跟打率或模拟对局胜负证明玩家能升段。

## 模块契约

1. [RiichiEnv](https://github.com/smly/RiichiEnv) 负责雀魂四人规则和合法动作。每个座位的 `SeatObservation.events` 需要包含该局从起手到当前的可见历史。RiichiEnv 0.4.12 原生事件可能仅为增量，后续决策应使用项目的座位封装。
2. 每次预测重建该座位的 `PlayerState`。进入编码器前重新屏蔽其他三家起手牌和摸牌，核对当前手牌数量、牌种与赤牌。使用 [mjai 0.2.1](https://pypi.org/project/mjai/0.2.1/) 自带的 `mlibriichi` 特征编码，无需安装 Rust 或启动 Docker。
3. `MortalPolicy.rank(obs)` 使用 [v3 的 934 × 34 特征与 46 个动作位置](https://github.com/Equim-chan/Mortal/blob/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2/libriichi/src/consts.rs)。按引擎合法动作限制模型输出，降序返回每个合法动作的原始下标及有限 Q 值。赤五独立编码。重复牌同分时优先摸切，吃碰组合相同则优先使用赤五。立直声明与舍牌分步处理，多种可杠牌另做一次选择。手牌或动作集合不兼容时由上层切换到规则策略。
4. `MortalPolicy.tenpai(obs)` 返回 `tenpai[3]`、`waits[3][34]` 与 `any_wait[34]`，缺模型时返回 `None`。所有值必须为 0 到 1 之间的有限数。

## 复跑与验收

执行测试前安装项目开发依赖，并校验两份模型。模型文件不存在时，带 `model` 标记的集成测试会跳过。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_mortal.py tests/test_mortal_inference.py
.\.venv\Scripts\python.exe scripts/bench_model.py --first-seed 1 --games 8
.\.venv\Scripts\python.exe scripts/bench_model.py --encoder-only --first-seed 0 --games 60
```

2026-12-12 在 Windows x64、Python 3.11.4、RiichiEnv 0.4.12、ONNX Runtime 1.32.0、每个会话两线程下得到以下结果。计时从完成座位观察封装后开始，含特征编码、推理和输出检查，排除模型初次加载、对局推进、HTTP 与界面显示。机器负载与浮点实现可能影响复跑时间或对局分支。

| 模式 | 校验方法 | 实测 |
|---|---|---|
| 完整双模型 | 四家轮流调用动作和听牌预测，包括只有一个动作的窗口。校验排序覆盖全部合法动作、无重复下标、分数有限，再执行第一项 | 8 个完整半庄，共 5,759 次决策，无异常。每次推理 P50 约 11 ms，P95 约 12 ms |
| 编码压力测试 | 优先和牌、声明、杠和鸣牌，其他情况按固定随机种子选择。每次检查重建手牌和特征掩码。该模式不执行网络推理 | 60 个完整半庄，共 59,891 次决策，覆盖 10 类动作，两次复跑计数一致。含 194 次加杠、69 次大明杠和 19 次暗杠 |

## 来源和迭代

[模型页](https://huggingface.co/hhim8826/mortal3-b40c192)标注 AGPL-3.0，[Mortal](https://github.com/Equim-chan/Mortal) 及本次使用的 mjai 0.2.1 包也附有 AGPL-3.0 许可。本仓库不提交权重。发布衍生软件前请核对对应版本的许可证和源代码提供要求。

更换模型时需要核对观测编码版本、动作编号、规则和训练目标，更新文件指纹与固定局面回归测试。保留旧版本作为对照，在同一组初始牌山和不同座位上独立比较整场结果。若模型改用其他输入或动作定义，单独实现对应的适配模块。

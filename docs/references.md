# GitHub 项目对照

[返回项目首页](../README.md) · 调研日期 2026-12-12

首版复用 RiichiEnv 的四麻规则、第三方 Mortal v3 权重、MJAI 编码以及本地视觉推理。项目中独立实现牌效分析、侧栏、牌面特征、事件校验和策略对照。下表链接固定在调研时的源码快照。安装版本见 [pyproject.toml](../pyproject.toml)、[推理依赖](../requirements-model.txt) 和 [识别依赖](../requirements-vision.txt)。仓库授权与模型、数据或图片的使用条件需分别核对。

| 项目与快照 | 许可 | 借鉴或复用 | 接入前要验证的事 |
| --- | --- | --- | --- |
| [latorc/MahjongCopilot](https://github.com/latorc/MahjongCopilot/tree/31be3de972bbe4b1261360ff61b18f1bb84babbe) | GPL-3.0 | [源码学习笔记](mahjong-copilot.md)。参考本人摸牌、MJAI 事件、同步和候选失效的处理 | 独立实现画面比较和本地重建实验，未接入上游程序、代理或自动操作 |
| [shinkuan/Akagi](https://github.com/shinkuan/Akagi/tree/d06c7881f0143b2fe6f0dfd0d0d75e646ff94585) | Apache-2.0 | 同类产品。参考局面维护、分析、模型建议与展示分层，以及可替换的机器人接口 | 先借鉴模块边界。整套客户端与多平台接入会扩大首期工作量 |
| [smly/RiichiEnv](https://github.com/smly/RiichiEnv/tree/d14ff66006dc1e82e0c4aed8aa543b2435ce5947) | Apache-2.0 | 已使用 Python 包。Rust 内核、Python 接口、雀魂规则预设、MJAI 事件回放、合法动作和本地模拟 | 已在 Windows 验证安装及完整模拟。用真实结算核对规则预设、赤牌、立直和多人荣和 |
| [Equim-chan/tensoul](https://github.com/Equim-chan/tensoul/tree/f840fae039b52e7af8afa436fd1a2808eb20bc80) | MIT | 参考雀魂牌谱到天凤六格式的字段转换 | 核对当前样本的字段和缺失信息。当前未实现牌谱导入 |
| [Equim-chan/mjai-reviewer](https://github.com/Equim-chan/mjai-reviewer/tree/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9) | Apache-2.0 | 参考逐巡复盘和候选动作展示。关注其中的 [convlog](https://github.com/Equim-chan/mjai-reviewer/tree/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9/convlog) 转换 | [本地入口](https://github.com/Equim-chan/mjai-reviewer/blob/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9/src/main.rs) 使用天凤六格式，网页可用的雀魂链接不能直接当成本地输入 |
| [EndlessCheng/mahjong-helper](https://github.com/EndlessCheng/mahjong-helper/tree/514bb97c5a6d157fa2ed1ac804a53cb9b559d7d0) | MIT | 参考舍牌后进张、改良、预期打点及按对手展示危险度的方式 | 先校验可见牌计数。危险度排序需单独验证后才能表达为概率 |
| [MahjongRepository/mahjong](https://github.com/MahjongRepository/mahjong/tree/9235fd56abd4f091bc679e804139656cc53836d2) | MIT | 独立核对向听、和牌形、役种、符番及点数 | 对齐规则选项后再比较。仅用于测试，避免线上出现两套规则来源 |
| [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal/tree/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2) | AGPL-3.0 | 本地对练使用第三方模型转换版本，参考 MJAI 接口与动作排序 | 需要匹配的模型文件。记录权重来源、适用规则、训练目标与版本，再与参考策略对比 |

## 实际安装的模型和视觉资料

- 动作排序和听牌预测来自[第三方 Mortal v3 模型页](https://huggingface.co/hhim8826/mortal3-b40c192)，版本、指纹及许可说明见[模型文档](model.md)。[reviewer FAQ](https://github.com/Equim-chan/mjai-reviewer/blob/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9/faq.md)提供排序分数的背景。模型分数不等同于雀魂段位收益。
- [mahjong-detector 0.0.6](https://pypi.org/project/mahjong-detector/0.0.6/) 作为通用检测器。PyPI 包声明 MIT，包内的 YOLO11n 权重元数据另标 AGPL-3.0。运行时用 ONNX Runtime CPU，模型 SHA-256 为 `fffd6d29aacf850526a4411b68b4e7c4a96957ee2f00f9076982b30dfde78c07`。
- [MahjongHelper 默认牌面参考](https://github.com/toki-2004/MahjongHelper/tree/9448b0eee7b90948e518d0bbf2c9e4d0e47be2f5/template_packs) 和 [日服公开的猫咪牌面说明](https://x.com/MahjongSoul_JP/status/1697459262837116939) 用于在本机生成识别特征。安装脚本按固定 SHA-256 检查参考数据，生成 `models/face-ink-v1.npz`。项目不随仓库分发参考图片、权重或生成的特征文件。项目内牌桌图案与牌面 SVG 单独绘制。
- [雀魂事件的第三方结构整理](https://github.com/EndlessCheng/mahjong-helper/blob/master/platform/majsoul/proto/lq/liqi.proto#L457-L466) 和 [MahjongRepository 的 Python 封装](https://github.com/MahjongRepository/mahjong_soul_api)仅作数据源调研，未作为真实客户端接入。完整取舍见[架构说明](architecture.md)。
- [RiichiKit 段位点数整理](https://riichikit.com/zh-cn/blog/mahjong-soul-rank-points)用于金南模拟档位估计。尚待用对应段位客户端结算交叉核对，不覆盖所有规则。

## 更换依赖前的验证

先固定一个可回退版本和同一批样本，再逐个更换规则、识别器或策略。识别器要单独报告拒判、误判和整排完全一致率，不能只报告检测框个数。策略需在相同对手和座位下比较。任何训练数据都要确认来源、时间范围、规则、许可及能否用于拟议用途。

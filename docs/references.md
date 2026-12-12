# GitHub 项目对照

[返回项目首页](../README.md) · 调研日期 2026-12-12

最接近成品的参考是 Akagi，最适合先验证的底层依赖是 RiichiEnv。项目的自定义部分集中在**目标选择、役满偏好和效果验证**。先用小样本验证库和数据格式，再决定是否复用代码。

下列链接固定到调研时读取的 Git HEAD。许可栏记录仓库标注，模型和数据需另查来源与使用条件。本次只查阅文档及相关源码，未克隆、运行或验证这些版本的组合。

| 项目与快照 | 许可 | 借鉴或复用 | 接入前要验证的事 |
| --- | --- | --- | --- |
| [shinkuan/Akagi](https://github.com/shinkuan/Akagi/tree/d06c7881f0143b2fe6f0dfd0d0d75e646ff94585) | Apache-2.0 | 同类产品。参考局面维护、分析、模型建议与展示分层，以及可替换的机器人接口 | 先借鉴模块边界。整套客户端与多平台接入会扩大首期工作量 |
| [smly/RiichiEnv](https://github.com/smly/RiichiEnv/tree/d14ff66006dc1e82e0c4aed8aa543b2435ce5947) | Apache-2.0 | 优先试用。Rust 内核、Python 接口、雀魂规则预设、MJAI 事件回放、合法动作和本地模拟 | 在 Windows 验证安装和回放。用真实结算核对规则预设、赤牌、立直和多人荣和 |
| [Equim-chan/tensoul](https://github.com/Equim-chan/tensoul/tree/f840fae039b52e7af8afa436fd1a2808eb20bc80) | MIT | 参考雀魂牌谱到天凤六格式的字段转换 | 核对当前样本的字段和缺失信息。首期仅接收本地文件，不依赖账号或下载服务 |
| [Equim-chan/mjai-reviewer](https://github.com/Equim-chan/mjai-reviewer/tree/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9) | Apache-2.0 | 参考逐巡复盘和候选动作展示。优先验证其中的 [convlog](https://github.com/Equim-chan/mjai-reviewer/tree/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9/convlog) 转换 | [本地入口](https://github.com/Equim-chan/mjai-reviewer/blob/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9/src/main.rs) 使用天凤六格式，网页可用的雀魂链接不能直接当成本地输入 |
| [EndlessCheng/mahjong-helper](https://github.com/EndlessCheng/mahjong-helper/tree/514bb97c5a6d157fa2ed1ac804a53cb9b559d7d0) | MIT | 参考舍牌后进张、改良、预期打点及按对手展示危险度的方式 | 先校验可见牌计数。危险度排序需单独验证后才能表达为概率 |
| [MahjongRepository/mahjong](https://github.com/MahjongRepository/mahjong/tree/9235fd56abd4f091bc679e804139656cc53836d2) | MIT | 独立核对向听、和牌形、役种、符番及点数 | 对齐规则选项后再比较。仅用于测试，避免线上出现两套规则来源 |
| [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal/tree/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2) | AGPL-3.0 | 可选学习型策略，参考 MJAI 接口与动作排序 | 需要匹配的模型文件。记录权重来源、适用规则、训练目标与版本，再与参考策略对比 |

## 两个影响选型的细节

**模型可用性。** [Mortal 作者的权重说明](https://gist.github.com/Equim-chan/cf3f01735d5d98f1e7be02e94b288c56)和 [reviewer 的构建说明](https://github.com/Equim-chan/mjai-reviewer/blob/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9/README.md)都提示需要单独考虑权重。即使先不接 Mortal，也可以用规则计算牌效、比较危险度并跑模拟。

**模型分数的单位。** [reviewer FAQ](https://github.com/Equim-chan/mjai-reviewer/blob/2dc5ec5c8b28517cfb45f57eb21536d9a8f67aa9/faq.md)解释了 Mortal 的 Q 值、顺位奖励和动作分布。模型偏好不能直接读作净点数、和牌率或放铳率。引擎若只提供推荐顺序，界面就只展示顺序。

## 最短验证路线

1. 先拿已知结果的本地 MJAI 四麻样本，验证 [RiichiEnv 的事件和规则接口](https://github.com/smly/RiichiEnv/blob/d14ff66006dc1e82e0c4aed8aa543b2435ce5947/README.md)。确认玩家视角、动作窗口和结算。
2. 再用同局的天凤六格式文件经 convlog 转换，比较两份回放的出牌、鸣牌、立直和点数变化。保留原雀魂规则信息，不能凭中间文件名推断规则。
3. 只有原始雀魂牌谱时，再依据样本验证上游转换。若关键信息缺失，标出缺项并暂停该局分析。
4. 最后比较策略。先让规则策略与候选模型读取完全相同的可见局面，再评估换模型和打开役满偏好的各自影响。

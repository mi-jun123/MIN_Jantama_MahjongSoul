# MahjongCopilot 如何从牌局事件生成建议

本文依据 [MahjongCopilot v0.6.0 的固定提交][version]，仅阅读本地缓存源码，未运行上游程序。上游采用 [GPL-3.0 许可][license]。以四人麻将和本地 Mortal 模型为例，程序怎样确认轮到谁行动？牌局变化后，上一条建议何时失效？

## 从 WebSocket 消息到本人视角

[BotManager][parse] 解析 WebSocket 消息，把[当前对局的消息][route]交给 GameState。后者将不同动作转成 MJAI 事件。模型收到的是按时间排列的牌局变化，包括谁摸牌、谁舍牌，以及鸣牌时手里消耗了哪几张。

[开局处理][start]记录场风、庄家、本场、供托、点数与宝牌指示牌。四家起手牌中，只有本人一栏填入实际牌，其他座位都用 `?` 占位。本人坐庄时，程序把十四张拆成十三张起手牌和一次摸牌。后续[他家摸牌][draw]仍保留动作和座位，牌面继续标为未知。

事件顺序会影响可选动作。[立直宣言和舍牌][reach]先后入队，程序等到下一条动作才处理立直成立。如果宣言牌被荣和，就[跳过成立事件][accept]。同理，[吃碰事件][call]分开记录他家打出的牌和本人拿出的两张牌，便于更新手牌。

## 先同步，再决定是否给建议

断线恢复时，GameState [逐条重放历史事件][sync]，[同步期间暂停显示待处理的建议][pending]。正常对局每收到[新动作][expire]，旧建议随即失效。若当前没有可选操作，程序[保留队列][queue]，等到需要决策时再交给模型。[批处理][batch]把前面的事件标成 `can_act=false`，只取最后一条的响应。这样可以补齐状态，又避免为已经过去的回合提示出牌。

[本地四麻引擎][engine]用 Brain 提取局面特征，DQN 结合合法动作掩码计算各动作的 Q 值，默认选最高分。界面把 Q 值经 [softmax 转成相对权重][weights]，[最多列三项][guide]，并以[百分比][percent]显示。即使某项显示 80%，也只能说明模型在这些候选中更偏好它。这个数字不能解释为和牌率、避四概率或预计段位分（PT）。评估雀杰段位收益，还需要终局顺位、点数及对应房间的结算规则。

## 本项目能从画面确认什么

本项目没有接入雀魂账号或对局协议。[侧栏][capture]比较连续稳定画面中的牌种与数量，保留赤五和重复牌的区别。若原有十三张都还在，多出一张六索，界面就标记“新增六索”。仅凭这两帧无法核实完整的摸切历史。

若十三张变成十一张，恰好少了四筒、五筒，[食替过滤][hand]会在排序前排除三筒和六筒。两端都有可能被吃进，程序不会擅自选一端扣减余量。缺少可信前帧时，侧栏会提示食替尚未核对。[可选桌况][context]可补充指示牌、已知副露、牌河和立直状态，分别核对每家立直者的现物。

另一个独立验证在本地对练中进行。[事件检查脚本][experiment]对照增量更新与完整历史重建，在 [60 个半庄的 59,891 个时点][field]得到一致结果。这项实验验证了本地事件处理的一致性。画面识别准确率与长期段位收益仍需分别测试。

[version]: https://github.com/latorc/MahjongCopilot/tree/31be3de972bbe4b1261360ff61b18f1bb84babbe
[license]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/main.py#L3-L8
[parse]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/bot_manager.py#L352-L361
[route]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/bot_manager.py#L391-L395
[start]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L272-L336
[draw]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L361-L376
[reach]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L390-L416
[accept]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L338-L345
[call]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L418-L460
[sync]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L221-L237
[pending]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L110-L119
[expire]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L175-L178
[queue]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/game_state.py#L591-L624
[batch]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/bot/bot.py#L65-L75
[engine]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/bot/local/engine.py#L21-L79
[weights]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/common/mj_helper.py#L211-L236
[guide]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/bot_manager.py#L442-L449
[percent]: https://github.com/latorc/MahjongCopilot/blob/31be3de972bbe4b1261360ff61b18f1bb84babbe/game/browser.py#L397-L405
[capture]: ../src/quehun/web/live-source.js
[hand]: ../src/quehun/hand.py
[context]: ../src/quehun/context.py
[experiment]: ../scripts/check_events.py
[field]: field-test.md

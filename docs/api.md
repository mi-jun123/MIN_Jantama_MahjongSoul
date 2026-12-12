# 本机 HTTP 接口

只在 127.0.0.1 运行。侧栏和模拟牌桌共享服务，状态相互独立。响应使用 `Cache-Control: no-store`。来自其他网站的 POST 返回 403。

## 实战侧栏

| 接口 | 输入与输出 |
| --- | --- |
| GET `/live.html` | 置顶侧栏。用户手动选择共享标签页，或导入本地图片 |
| POST `/api/live/frame` | 请求体为手牌区域的 JPEG 或 PNG。宽 160–2048，高 40–1080。返回立牌与当帧分析结果。可靠时另外返回本人副露 `detected_melds` 和按钮 `prompts` |
| POST `/api/live/table` | 1440×810、只保留宝牌区和中央牌河、计分台区的 JPEG 或 PNG。返回 `context`、`note`、`ms`。可另含 `river_slots`、`offer` 或 `glow`。没有可靠桌况时 `context` 为 null |
| POST `/api/live/hand` | JSON，必填 `hand` 为 1 至 14 张立牌，保留画面顺序。可选 `previous` 和 `context` 用于推断刚发生的吃碰及结合桌况排序 |
| POST `/api/live/plan` | 等牌时预判。JSON 包含 `hand` 和可选的 `context`，返回 `status`、`options`、`ms` |
| POST `/api/live/call` | 给定来牌判断吃、碰或过。返回 `advice` 与 `ms`。不可鸣牌时 `advice` 可为 null |
| GET `/api/live/mortal` | 预热已安装的模型，返回 `available` 与 `note`，不接收画面 |
| POST `/api/live/mortal` | 对本次已核对的动作执行 Mortal 推理，返回 `engine`、`note`、`ms` 与可选的替换建议 |
| GET `/field.html` | 独立实战记录，仅在浏览器存储。没有服务端写入接口 |
| GET `/api/health` | 启动器复用端口前核对服务名 `min-jantama` |

各分析接口均无状态，不创建游戏实例。`ms` 只统计服务处理时间。共享画面时由浏览器确认前后手牌、合并桌况和丢弃旧响应。两个图像接口每次最多 2,000,000 字节。媒体类型不符返回 415，图像过大返回 413，图像无效返回 422，图像识别依赖缺失或模型校验失败返回 503。手动录入可以独立使用。

### 本机模型

调用方先保留原始的规则建议，再向 `/mortal` 发送同一手牌、桌况和当前动作。不能传牌山、对手暗牌、任意事件流或自选模型路径。

```json
{
  "kind": "discard",
  "hand": ["1m","2m","3m","4p","5pr","6p","7m","8m","9m","3s","4s","E","E","N"],
  "drawn": "N", "available": ["riichi"],
  "context": {
    "scores": [25000,25000,25000,25000], "remaining": 54, "kyoku": 2,
    "round_wind": "S", "seat_wind": "E", "indicators": ["8p"]
  }
}
```

- `kind=discard` 继承手牌接口。只有确认本次摸牌时才传 `drawn`，与刚吃碰前的 `previous` 互斥。`available` 可包含 `riichi`、`win`，默认空。模型返回 `decision=discard|riichi`、`candidates` 与匹配首选的 `riichi_advice`。没有立直按钮时，附带的立直提示仍是有条件的规则判断。
- `kind=call` 继承来牌接口，必须传非空的 `available`。自动来源应传 `in_river=true`，只在确认按钮和来牌后请求。模型返回 `decision=chi|pon|pass` 与 `advice`。
- `engine=mortal` 表示返回了模型计算的替换建议。`engine=rules` 时保留原始结果，`note` 解释原因。无权重、推理异常、仅有一种选择、本人已立直、和牌优先、本人副露不完整等均可触发回退。请求结构或可见牌冲突返回 422。网络异常和超时由客户端处理。

### 来牌前后的判断

`/plan` 接受 13、10、7、4 或 1 张等待手牌。返回状态为 `ready`、`locked`、`unavailable` 或 `check`。每项包含来牌 `offered`、动作类别 `kind`、消耗组合 `combinations` 和对应建议。吃只考虑上家，碰用座位 1 代表任意对手。预判中的座位不表示实际发生了舍牌。

下例为发给 `/call` 的请求。下家刚打出的红中已包含在牌河中，故 `in_river` 为 true。服务端先核对该家最后一张牌，再从副本中移除这一张，避免计数两次。

```json
{
  "hand": ["1m","2m","3m","1p","2p","3p","6s","7s","4p","4p","C","C","9m"],
  "offered": "C",
  "seat": 1,
  "available": ["pon"],
  "in_river": true,
  "context": {"rivers": [[],["C"],[],[]], "seat_wind": "S", "round_wind": "E"}
}
```

此例建议 `pon`，消耗 `["C","C"]`，再打 `9m`。结果动作还包括 `chi`、`pass`、`check`。未填 `available` 时枚举吃和碰，提供时只考虑列出的动作。包含 `win` 时优先核对和牌。未填 `in_river` 时视为尚未计入牌河，若填写为 true 但末张不符则返回 422。

`/table` 返回的 `river_slots` 对应四家已读牌的原始格位 0–17，供浏览器核对相邻画面并传入 `/mortal` 的 `context.river_slots`。每一行与对应的牌河等长、严格递增，保留中间漏识的空位。舍牌标记 `offer` 与仅有亮框的 `glow` 互斥，格式为 `{"seat":3,"tile":"2p"}`。三者都在 `/table` 返回的 `context` 外。客户端仍需检查当前按钮与牌河末张。

### 吃牌后请求示例

```json
{
  "hand": ["1m","3m","6m","8m","9m","3p","6p","6s","8s","F","F"],
  "previous": ["1m","3m","6m","8m","9m","3p","4p","5p","6p","6s","8s","F","F"],
  "context": {
    "indicators": ["4s"],
    "rivers": [["1p"], ["9m","E"], [], ["C"]],
    "riichi": [false,true,false,false],
    "melds": ["3p","4p","5p"]
  }
}
```

- 牌名使用 MJAI 编码。0 至 3 号位分别为本人、下家、对家、上家。`rivers` 和 `riichi` 如提供都须有四项。立直状态使用布尔值。桌况字段均可省略，未知信息不填。
- `scores` 为四家整百点数，顺序与牌河一致，`kyoku` 为 1 到 4，`remaining` 为 0 到 70。模型只处理余牌至多 69 张的决策窗口。完整副露按画面从左到右排列，最新在左。
- `seat_wind` 与 `round_wind` 分别为自风和场风，取值为 `E`、`S`、`W`、`N`。风位不计入可见牌张数。
- `indicators` 填 0 至 5 张指示牌。系统计算实际宝牌。河牌排除被鸣走的牌。`melds` 只填本人完整固定面子，含吃进、碰进的牌与杠的第 4 张。自动识别暂只支持完整吃碰。最多 16 张。
- `previous` 为鸣牌前稳定的等待手牌。此例少了四筒和五筒，`call_limits` 返回 `["3p","6p"]`。副露已包含这次吃牌，进张核算只扣一次。前后手牌无法对应时跳过食替推断。
- `/frame` 的 `detected_melds` 来自右下角副露，与 `hand` 分开。只有客户端在 `/hand` 的 `context.melds` 中明确提供才影响此处的桌况排序。

### 分析结果

`/frame` 与 `/hand` 都返回 `hand`、`status`、`message`、`note`、`candidates`、`call_limits`、`context_used` 和 `ms`。`context_used` 表示本次分析已采用额外信息。冲突时撤回对应桌况和现物结论，仍保留可确定的本巡食替限制。

门清首选舍牌能听牌时，可能另有 `riichi_advice`，包含 `action`（`riichi`、`hold` 或 `check`）、`discard` 和 `reason`。已知点数或余牌不足时建议暂缓。副露听牌候选可能带 `ron_priority`，2 为确认至少一种有役普通荣和且未见舍牌振听，1 为无法确认，0 为已见尽、舍牌振听或未见普通荣和役种。所有动作仍需以游戏实际提示为准。

| status | 界面行为 |
| --- | --- |
| ready | 14、11、8、5 或 2 张，可显示候选。直播需要连续两帧完整手牌一致 |
| waiting | 13、10、7、4 或 1 张，可核对识别结果，等待摸牌或鸣牌，不显示旧建议 |
| checking | 牌面或数量待确认、本人已立直或没有可给出的普通舍牌动作，暂停建议 |
| complete | 已构成和牌形，需核对役种和实际提示，不推荐舍牌 |

每个候选包含 `index`、`tile`、`shanten`、`ukeire`、`improvements`、`reason`、`safety` 和 `safe_seats`。`index` 为原始手牌的零基下标。`improvements` 含进张牌名与未见张数上限。`safe_seats` 只列出在相应立直者本人的牌河中看到该牌的座位编号，不能据此断言对其他人也安全。

## 本地对练 v1

前端挂载在 / ，同源。对练 POST 使用 application/json。成功返回下列完整快照。错误返回 JSON detail，409 表示动作过期，应拉取最新状态。单个本地服务可同时操作多场独立对局。刷新后用 sessionStorage 中的 id 取最新快照，404 时新建。

- POST /api/games 新建并开打，参数 `{"rank":"雀杰","stars":1,"engine":"auto","seat":0}`。rank 为雀杰或雀豪，stars 1–3，engine 为 auto 或 rules，seat 为起始东南西北 0–3 或随机 -1。字段均可省略。默认四人金南雀杰一星，起始东家。
- GET /api/games/{id}
- POST /api/games/{id}/play 参数 `{"version":0,"index":3}`，index 为当前 actions 中的动作编号
- POST /api/games/{id}/next 参数 `{"version":1}`，仅适用于 round_end。

## Game.view() 字段

Game.view() 的座位使用绝对编号。服务先按原始座位结算，再统一转换为 0 本人、1 下家、2 对家、3 上家。players 中额外保留 start_seat 处理同分。牌使用 MJAI 字符串 1m–9m、5mr、5pr、5sr、E、S、W、N、P、F、C 等。

```json
{
  "phase": "playing",
  "round": "东一局",
  "honba": 0, "kyotaku": 0, "remaining": 69, "dealer": 0, "dora": ["5p"],
  "players": [
    {"seat": 0, "wind": "东", "score": 25000, "riichi": false, "count": 14,
     "river": [{"tile": "9p", "riichi": false, "called": false}],
     "melds": [{"type": "pon", "tiles": ["P","P","P"]}]}
  ],
  "hand": ["1m", "5mr", "9p"], "drawn": "9p",
  "declaring": false, "last_discard": null,
  "actions": [
    {"index": 0, "type": "dahai", "tile": "9p", "label": "打九筒", "consumed": [], "tsumogiri": true, "slot": 2}
  ],
  "result": null
}
```

示意中手牌、玩家和动作列表均已缩短。hand 包含新摸牌且新摸牌放最后，drawn 无时为 null。actions 为 describe_actions(obs) 输出，index 与原始 legal_actions() 列表一致，type 为 MJAI 动作类型 dahai/reach/chi/pon/ankan/kakan/daiminkan/hora/ryukyoku/none，tile 可为 null，label 是可直接用于按钮的中文文案，吃牌需可区分组合。请保证 phase 为 playing 时所有动作均可操作。round_end 或 game_end 时 actions 为空，result 为 `{"title":"下家自摸","deltas":[-1000,3000,-1000,-1000]}`，players.score 已结算。

slot 为舍牌对应的 hand 下标，其他动作取 null。tsumogiri 表示摸切。declaring 表示立直宣言后选择舍牌。普通舍牌引发响应时，last_discard 为 `{"seat":3,"tile":"7s"}`，其余为 null。deltas 含本局立直扣分。

## 服务补充字段（与上面字段同层）

```json
{
  "id": "random", "version": 0, "rank": "雀杰", "stars": 1, "seat": 0,
  "engine": "Mortal v3", "engine_mode": "auto",
  "notice": null, "pt": null,
  "advice": {
    "index": 0, "reason": "打出后1 向听，进张还有 12 张未见。", "ms": 10,
    "source": "Mortal v3", "tenpai": [0.05, 0.12, 0.06],
    "yakuman": null,
    "candidates": [{"index": 0, "shanten": 1, "ukeire": 12, "risk": "未见立直"}]
  }
}
```

notice 是可空提示，pt 为终场自家预估段位分变化（有正负），其余阶段为 null。advice 在结算时为 null。index 关联 actions，candidates 给 1–3 个候选（推荐第一），非舍牌时 shanten / ukeire / risk 可为 null。tenpai 按下家、对家、上家排列，模型不可用时取 null。yakuman 是可空役满路线提示。仅在前端切换显隐，不影响引擎。服务入口 quehun.server:app，默认端口 8765。

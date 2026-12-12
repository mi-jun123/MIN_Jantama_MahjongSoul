# 本地对练接口 v1

前端挂载在 / ，同源。POST 均使用 application/json。成功返回下列完整快照。错误返回 JSON detail，409 表示动作过期，应拉取最新状态。单个本地服务可同时操作多场独立对局。刷新后用 sessionStorage 中的 id 取最新快照，404 时新建。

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

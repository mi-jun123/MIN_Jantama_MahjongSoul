"""Public table projection. Never use RiichiEnv.hands, wall or mjai_log here."""

from __future__ import annotations

import json

from riichienv import ActionType

_WINDS = "东南西北"
_NUMBERS = "一二三四五六七八九"
_NAMES = dict(zip("ESWNPFC", "东南西北白发中", strict=True))
_SUITS = {"m": "万", "p": "筒", "s": "索"}
_TILES = tuple(f"{n}{s}" for s in _SUITS for n in range(1, 10)) + tuple(_NAMES)
_RED = {16: "5mr", 52: "5pr", 88: "5sr"}
_LABELS = {
    "dahai": "打",
    "chi": "吃",
    "pon": "碰",
    "daiminkan": "明杠",
    "ankan": "暗杠",
    "kakan": "加杠",
    "none": "过",
    "reach": "立直",
    "ryukyoku": "九种九牌",
}
_DRAWS = {
    "exhaustive_draw": "荒牌流局",
    "kyushu_kyuhai": "九种九牌",
    "sufuurenta": "四风连打",
    "suucha_riichi": "四家立直",
    "suukansanra": "四杠散了",
    "sanchaho": "三家和",
    "nagashimangan": "流局满贯",
}


def tile(id: int) -> str:
    """Convert a physical 0–135 tile to a red-aware MJAI name."""
    if not 0 <= id < 136:
        raise ValueError("牌编号超出 0 到 135 范围")
    return _RED.get(id) or _TILES[id // 4]


def tile_name(pai: str) -> str:
    if pai in _NAMES:
        return _NAMES[pai]
    prefix = "赤" if pai.endswith("r") else ""
    return prefix + _NUMBERS[int(pai[0]) - 1] + _SUITS[pai[1]]


def _hand_ids(obs) -> list[int]:
    ids = sorted(obs.hand)
    if obs.drawn_tile is not None:
        ids.remove(obs.drawn_tile)
        ids.append(obs.drawn_tile)
    return ids


def describe_actions(obs) -> list[dict]:
    """Keep legal_actions indices, including distinct copies of a tile."""
    ids = _hand_ids(obs)
    actions = []
    for index, action in enumerate(obs.legal_actions()):
        event = json.loads(action.to_mjai())
        kind = event["type"]
        pai = tile(action.tile) if action.tile is not None else None
        consumed = event.get("consumed", [])
        slot = ids.index(action.tile) if kind == "dahai" else None
        if kind == "hora":
            label = "自摸" if action.action_type == ActionType.Tsumo else "荣和"
        elif kind in ("pon", "chi"):
            label = _LABELS[kind] + " " + "＋".join(map(tile_name, consumed))
        elif kind in ("reach", "none", "ryukyoku"):
            label = _LABELS[kind]
        else:
            label = _LABELS[kind] + tile_name(pai)
        actions.append(
            {
                "index": index,
                "type": kind,
                "tile": pai,
                "label": label,
                "consumed": consumed,
                "slot": slot,
                "tsumogiri": slot is not None and action.tile == obs.drawn_tile,
            }
        )
    return actions


def _result_title(events, human):
    def name(seat):
        return ("自家", "下家", "对家", "上家")[(seat - human) % 4]

    winners = [e for e in events if e["type"] == "hora"]
    if winners:
        first = winners[0]
        if first["actor"] == first["target"]:
            return name(first["actor"]) + "自摸"
        players = "、".join(name(e["actor"]) for e in winners)
        return players + "荣和 · " + name(first["target"]) + "放铳"
    draw = next((e for e in events if e["type"] == "ryukyoku"), {})
    return _DRAWS.get(draw.get("reason"), "流局")


def snapshot(events, human, scores, sticks, phase, obs=None) -> dict:
    """Replay one masked hand, including the final discard before settlement."""
    opening = next(e for e in events if e["type"] == "start_kyoku")
    dealer = opening["oya"]
    players = [
        {
            "seat": seat,
            "wind": _WINDS[(seat - dealer) % 4],
            "score": scores[seat],
            "riichi": False,
            "count": 13,
            "river": [],
            "melds": [],
        }
        for seat in range(4)
    ]
    hand = opening["tehais"][human].copy()
    dora = [opening["dora_marker"]]
    remaining = 70
    declaring = set()
    for event in events:
        kind = event["type"]
        if kind == "dora":
            dora.append(event["dora_marker"])
        if "actor" not in event:
            continue
        actor = event["actor"]
        player = players[actor]
        if kind == "tsumo":
            remaining -= 1
            player["count"] += 1
            if actor == human:
                hand.append(event["pai"])
        elif kind == "reach":
            declaring.add(actor)
        elif kind == "reach_accepted":
            player["riichi"] = True
        elif kind == "dahai":
            # A call decision may fall between this discard and reach_accepted.
            if actor in declaring:
                player["riichi"] = True
            player["river"].append(
                {
                    "tile": event["pai"],
                    "riichi": actor in declaring,
                    "called": False,
                }
            )
            declaring.discard(actor)
            player["count"] -= 1
            if actor == human:
                hand.remove(event["pai"])
        elif kind in ("pon", "chi", "daiminkan", "ankan", "kakan"):
            consumed = event["consumed"]
            tiles = consumed.copy()
            if kind == "kakan":
                # The exposed pon was already removed from the hand.
                meld = next(
                    m
                    for m in player["melds"]
                    if m["type"] == "pon" and m["tiles"][0][:2] == event["pai"][:2]
                )
                meld["type"] = kind
                meld["tiles"].append(event["pai"])
                consumed = [event["pai"]]
            else:
                if kind != "ankan":
                    players[event["target"]]["river"][-1]["called"] = True
                    tiles.append(event["pai"])
                    tiles.sort()
                player["melds"].append({"type": kind, "tiles": tiles})
            player["count"] -= len(consumed)
            if actor == human:
                for pai in consumed:
                    hand.remove(pai)

    last = events[-1]
    response = last["type"] == "dahai" and obs is not None
    result = None
    if obs is None:
        hand.sort(key=lambda t: _TILES.index(t[:2]))
        result = {
            "title": _result_title(events, human),
            "deltas": [score - start for score, start in zip(scores, opening["scores"], strict=True)],
        }
    else:
        # The physical copy determines whether the action is a tsumogiri.
        hand = [tile(i) for i in _hand_ids(obs)]
    return {
        "phase": phase,
        "round": tile_name(opening["bakaze"]) + _NUMBERS[opening["kyoku"] - 1] + "局",
        "honba": opening["honba"],
        "kyotaku": sticks,
        "dealer": dealer,
        "remaining": remaining,
        "dora": dora,
        "players": players,
        "hand": hand,
        "drawn": tile(obs.drawn_tile) if obs is not None and obs.drawn_tile is not None else None,
        "actions": describe_actions(obs) if obs is not None else [],
        "declaring": human in declaring,
        "last_discard": {"seat": last["actor"], "tile": last["pai"]} if response else None,
        "result": result,
    }

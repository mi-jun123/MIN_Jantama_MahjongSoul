"""Guarded inference over a single visible four-player table, without a game session."""

import logging
import math
from collections import Counter
from threading import Lock
from time import perf_counter

from . import coach
from .analysis import KINDS
from .calls import advise_call, analyze_discard
from .context import TableContext
from .hand import _validate, validate_observation, validate_waiting_hand
from .mortal import ModelError
from .reach import advise_riichi

_RED = {"5mr": 34, "5pr": 35, "5sr": 36}
_REACH, _PON, _PASS = 37, 41, 45
_LOADING = Lock()
_LOG = logging.getLogger(__name__)


def _policy():
    # The practice table and sidebar can share the immutable ONNX session.
    # No hands, events or request results are cached here.
    with _LOADING:
        return coach.load_model()


def available() -> dict:
    """Prime the optional CPU session without processing any image or hand."""
    try:
        _policy()
        from .mortal.snapshot import rank_snapshot

        if not callable(rank_snapshot):
            raise ModelError("缺少特征编码器")
    except Exception:
        return {"available": False, "note": "模型不可用，已切换规则"}
    return {"available": True, "note": "Mortal v3 已就绪"}


def _rank(hand: list[str], table: TableContext, codes: list[int], **kwargs) -> list[int]:
    from .mortal.snapshot import rank_snapshot

    if not codes or len(set(codes)) != len(codes):
        raise ModelError("动作编码有误")
    try:
        scores = rank_snapshot(_policy(), hand, table, codes, **kwargs)
    except ValueError as exc:
        raise ModelError("不能编码当前画面") from exc
    order = [code for code, _ in scores]
    if (
        len(order) != len(codes)
        or set(order) != set(codes)
        or not all(math.isfinite(value) for _, value in scores)
    ):
        raise ModelError("模型动作不完整")
    return order


def _code(name: str) -> int:
    return _RED[name] if name in _RED else KINDS[name]


def _call_code(option: dict) -> int:
    if option["action"] == "pon":
        return _PON
    claimed = KINDS[option["offered"][:2]]
    return 38 + sum(KINDS[t[:2]] < claimed for t in option["consumed"])


def _rules(note: str) -> dict:
    return {"engine": "rules", "note": note}


def _partial(table: TableContext) -> str:
    if not table.observed:
        return "仅手牌 · 同向听排序"
    return "画面估计 · 未包含完整牌序"


def _followups(options, chosen):
    """Use identical yaku/kuikae constraints before and after a confirmed call."""
    return {
        _code(item["discard"]): item
        for item in options
        if _call_code(item) == _call_code(chosen)
        and Counter(item["consumed"]) == Counter(chosen["consumed"])
    }


def _discard(hand, table, previous, drawn, buttons):
    if drawn is not None and (drawn not in hand or previous is not None):
        raise ValueError("新增牌必须来自当前手牌且不能同时是吃碰后舍牌")
    if buttons - {"riichi"}:
        return _rules("动作与舍牌时机不符")
    result = analyze_discard(hand, previous, table, candidate_limit=None)
    if result["status"] != "ready":
        return _rules("请先核对手牌或和牌")
    if table.observed and not result["context_used"]:
        return _rules("桌况冲突")
    if previous is not None and not result["call_limits"]:
        return _rules("食替限制未确认")
    candidates = result["candidates"]
    choices = {_code(c["tile"]): c for c in candidates}
    min_shanten = min(c["shanten"] for c in candidates)
    # Keep the same safety floor as the visible rules. The net may only see
    # a subset of the river and has no evidence of post-riichi passed tiles.
    defend = bool(table.opponents) and min_shanten >= 2
    preserve = not table.opponents and (
        not table.observed or drawn is None or min_shanten == 0 or table.remaining == 0
    )
    safest = max(len(c["safe_seats"]) for c in candidates)
    best_ron = max((c.get("ron_priority", 1) for c in candidates if c["shanten"] == 0), default=0)
    constrained = {
        code
        for code, item in choices.items()
        if (not defend or len(item["safe_seats"]) == safest)
        and (not preserve or item["shanten"] == min_shanten)
        and (not preserve or item.get("ron_priority", 1) >= best_ron)
    }
    can_reach = (
        "riichi" in buttons
        and len(hand) == 14
        and not table.melds
        and previous is None
        and (table.scores is None or table.scores[0] >= 1000)
        and (table.remaining is None or table.remaining >= 4)
    )
    declare = []
    if can_reach:
        for code, item in choices.items():
            reach = advise_riichi(hand, item, table)
            if reach and reach["action"] != "hold" and item["ukeire"]:
                declare.append(code)
    if len(choices) < 2 and not declare:
        return _rules("仅有一种舍牌")
    order = _rank(
        hand,
        table,
        [*choices, *([_REACH] if declare else [])],
        drawn=drawn,
        after_call=previous is not None,
    )
    declared = order[0] == _REACH
    if declared:
        # The declaration is a separate action. Its own discard mask must
        # contain only the confirmed tenpai-preserving candidates.
        order = _rank(hand, table, declare, drawn=drawn, declared=True)
        picks = [choices[code] for code in order[:3]]
    else:
        ordered = [code for code in order if code != _REACH]
        # Stable partition keeps alternatives for comparison even when the
        # safety floor or the hand-only shanten condition limits first choice.
        ordered.sort(key=lambda code: code not in constrained)
        picks = [choices[code] for code in ordered[:3]]
    best = picks[0]
    reach = advise_riichi(hand, best, table)
    if reach:
        if declared:
            reach = dict(reach, action="riichi", reason="已核对宣言牌，仍需确认振听和牌山。")
        elif "riichi" in buttons and not can_reach:
            reach = dict(reach, action="hold", reason="点数或余牌数不足，请核对立直条件。")
        elif can_reach and reach["action"] != "hold":
            reach = dict(reach, action="hold", reason="本次倾向不立直，保留换听和防守选择。")
    return {
        "engine": "mortal",
        "note": _partial(table),
        "candidates": picks,
        "riichi_advice": reach,
        "decision": "riichi" if declared else "discard",
    }


def _reaction(hand, table, offered, seat, buttons, in_river):
    validate_waiting_hand(hand)
    if not buttons or not buttons <= {"chi", "pon"}:
        return _rules("等待吃碰按钮确认")
    if "chi" in buttons and seat != 3:
        return _rules("来牌方向与按钮不一致")
    if table.remaining == 0:
        return _rules("余牌数为零，请核对海底")
    if in_river:
        if table.rivers[seat][-1:] != [offered]:
            raise ValueError("来牌与对应牌河末张不符")
        table = table.model_copy(deep=True)
        # Leave the original index for the encoder to position this discard.
        table.rivers[seat].pop()
    options = []
    baseline = advise_call(hand, offered, seat, table, available=buttons, options_out=options)
    if not baseline or baseline["action"] == "check" or not options:
        return _rules("没有通过有役与安全核对的鸣牌")
    # The model distinguishes three chi patterns, but not red-five choices
    # within one pattern. Rule ordering resolves the remaining copy choices.
    by_code = {}
    for option in options:
        by_code.setdefault(_call_code(option), option)
    choice = _rank(hand, table, [*by_code, _PASS], offered=offered, seat=seat)[0]
    if choice == _PASS:
        advice = {
            "action": "pass",
            "seat": seat,
            "offered": offered,
            "discard": None,
            "consumed": [],
            "reason": "保留当前手牌，暂不鸣牌。",
            "pass_shanten": baseline["pass_shanten"],
            "pass_ukeire": baseline["pass_ukeire"],
        }
    else:
        advice = by_code[choice]
        follow = _followups(options, advice)
        if len(follow) > 1:
            after = list(hand)
            for name in advice["consumed"]:
                after.remove(name)
            fixed = table.model_copy(deep=True)
            if in_river and fixed.river_slots is not None:
                fixed.river_slots[seat].pop()
            # The newest group is leftmost in the detected row.
            fixed.melds[:0] = [*advice["consumed"], offered]
            # Reuse the actual discard path, including the ordinary-ron and
            # safety checks. The same observation after the click should
            # lead to the same follow-up and never lose a confirmed yaku.
            next_move = _discard(after, fixed, hand, None, set())
            if next_move["engine"] == "mortal":
                discard = next_move["candidates"][0]["tile"]
                advice = follow[_code(discard)]
    return {
        "engine": "mortal",
        "note": "来牌估计 · 未包含完整牌序",
        "decision": advice["action"],
        "advice": advice,
    }


def decide(entry) -> dict:
    """Return only a checked replacement. The caller retains its rule analysis."""
    started = perf_counter()
    table = entry.context or TableContext()
    buttons = set(entry.available)
    hand = entry.hand
    try:
        _validate(hand, "手牌")
        validate_observation(hand, table)
        if "win" in buttons or table.riichi[0]:
            result = _rules("优先核对和牌或本人立直")
        elif len(table.melds) != ((14 - len(hand)) // 3) * 3:
            result = _rules("本人副露不完整或含杠")
        elif entry.kind == "discard":
            result = _discard(hand, table, entry.previous, entry.drawn, buttons)
        else:
            result = _reaction(hand, table, entry.offered, entry.seat, buttons, entry.in_river)
    except ValueError:
        raise
    except Exception as exc:
        _LOG.warning("Live Mortal fallback (%s)", type(exc).__name__)
        result = _rules("模型不可用或输入不完整")
    return {**result, "ms": round(1000 * (perf_counter() - started), 1)}

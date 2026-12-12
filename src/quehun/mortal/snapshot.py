"""Mortal v3 features for one visible four-player screen, without a synthetic game.

The row numbers are part of the v3 model input format. A blank feature means
there is no positive evidence for it. V3 has no distinct missing-value signal,
so this is an approximate evaluation, even with a perfectly recognized hand.
"""

from __future__ import annotations

from collections import Counter
from math import exp
from typing import NamedTuple

from riichienv import Conditions, HandEvaluator, Meld, MeldType, calculate_shanten

from ..analysis import KINDS
from ..calls import _options
from ..context import TableContext, _fits_melds
from ..hand import _inventory, _validate
from .policy import ModelError, MortalPolicy

_RED = {"5mr": 34, "5pr": 35, "5sr": 36}
_WINDS = "ESWN"


class _Snapshot(NamedTuple):
    features: object
    mask: object

    def encode_obs(self, version: int, kan: bool):
        """Match the input side of MortalPolicy._evaluate, including its mask check."""
        if version != 3 or kan:
            raise ModelError("画面快照只支持四麻 v3 的非杠动作。")
        return self.features, self.mask


def _kind(name: str) -> int:
    return KINDS[name[:2]]


def _tiles(x, row, names, *, meld=False):
    for kind, count in Counter(map(_kind, names)).items():
        x[row : row + count, kind] = 1
    for name in names:
        if name in _RED:
            x[row + 4 + (0 if meld else _RED[name] - 34)] = 1


def _number(x, row, value, cap, intervals, *, basis_cap=None):
    """One normalized scalar and Gaussian basis functions for the same quantity."""
    if value < 0:
        # Negative scores map to an entirely blank v3 score block.
        return
    x[row] = min(max(value, 0), cap) / cap
    position = value * intervals / (basis_cap or cap)
    for center in range(1, intervals):
        x[row + center] = exp(-0.5 * (position - center) ** 2)


def _table(x, context: TableContext):
    kyoku, scores, remaining = context.kyoku, context.scores, context.remaining
    if kyoku is not None:
        if type(kyoku) is not int or not 1 <= kyoku <= 4:
            raise ModelError("局数不在一至四局内。")
        x[51 + kyoku - 1] = 1
        if context.round_wind:
            x[61] = (4 * (context.round_wind != "E") + kyoku - 1) / 7
    for i, wind in enumerate((context.round_wind, context.seat_wind)):
        if wind:
            x[59 + i, _kind(wind)] = 1
    if remaining is not None:
        if type(remaining) is not int or not 0 <= remaining <= 69:
            raise ModelError("剩余摸牌数与当前决策窗口不符。")
        x[751] = remaining / 69
    if scores is not None:
        if len(scores) != 4 or any(type(s) is not int or s % 100 for s in scores):
            raise ModelError("需要四家当前点数。")
        for seat, score in enumerate(scores):
            _number(x, 7 + seat * 10, score, 100_000, 10, basis_cap=50_000)
        # Ties depend on the original dealer, not the viewer's position.
        ahead = sum(s > scores[0] for s in scores)
        if scores.count(scores[0]) == 1:
            x[47 + ahead] = 1
        elif context.seat_wind and kyoku:
            first = (_WINDS.index(context.seat_wind) + kyoku - 1) % 4
            tied = sum(s == scores[0] and (first + i) % 4 < first for i, s in enumerate(scores))
            x[47 + ahead + tied] = 1
    for i in range(1, 4):
        if context.riichi[i]:
            x[898 + i] = x[901 + i] = 1


def _rivers(x, context, bonuses, offered, seat):
    # Preserve holes in the exposed rows. No opponent draws, tedashi flags,
    # declaration tiles or interleaved event order are inferred from a screen.
    positions = context.river_slots
    if positions is not None and len(positions) != 4:
        raise ModelError("牌河格位应与四家座次对应。")
    rows = []
    for i, river in enumerate(context.rivers):
        tiles = list(river)
        slots = list(positions[i]) if positions is not None else list(range(len(tiles)))
        if i == seat:
            tiles.append(offered)
            if len(slots) == len(river):
                slots.append(slots[-1] + 1 if slots else 0)
        if (
            len(slots) != len(tiles)
            or any(type(j) is not int or j < 0 or (positions is not None and j >= 18) for j in slots)
            or slots != sorted(set(slots))
        ):
            raise ModelError("牌河格位与画面牌张不对应。")
        rows.append((tiles, slots))
    latest = max((slots[-1] for _, slots in rows if slots), default=0)
    for i, (tiles, slots) in enumerate(rows):
        _tiles(x, 768 + 7 * i, tiles)
        start, step, offset = (166 + (i - 1) * 195, 8, 3) if i else (69, 4, 1)
        for tile, slot in zip(tiles, slots, strict=True):
            k = _kind(tile)
            x[start + 24 * step, k] = exp(-0.2 * (latest - slot))
            for turn in (slot if slot < 6 else None, 6 + slots[-1] - slot):
                if turn is None or turn >= 24:
                    continue
                row = start + step * turn + offset
                x[row, k] = 1
                x[row + 1] = tile in _RED
                x[row + 2] = bonuses[k] > 0


def _shape(x, ids, context, drawn_index, offered, melds, unseen, after_call):
    """Pre-draw waits and discard changes, as opposed to guesses about the draw."""
    river = set(map(_kind, context.rivers[0]))
    before = ids if offered is not None else None
    current_kind = _kind(offered) if offered is not None else None
    if drawn_index is not None:
        before = ids[:drawn_index] + ids[drawn_index + 1 :]
        current_kind = ids[drawn_index] // 4
    base = None
    if before is not None:
        base = calculate_shanten(before)
        if base == 0:
            waits = HandEvaluator(before, melds).get_waits()
            for wait in waits:
                if unseen[wait] or wait == current_kind:
                    x[905, wait] = 1
            x[906] = bool(river.intersection(waits))
    if offered is not None:
        x[907 + min(base, 6)] = 1
        return set()

    after = {t // 4: ids[:i] + ids[i + 1 :] for i, t in enumerate(ids)}
    distances = {k: calculate_shanten(rest) for k, rest in after.items()}
    if after_call:
        # Native v3 updates shanten immediately on calling, before discarding.
        base = max(0, calculate_shanten(ids))
    elif base is None and len(set(distances.values())) == 1:
        base = min(distances.values())
    if base is not None:
        x[907 + min(base, 6)] = 1
        for k, distance in distances.items():
            if distance in (base, base - 1):
                x[920 + base - distance, k] = 1

    tenpai = {k for k, n in distances.items() if n == 0}
    if tenpai and context.seat_wind and context.round_wind:
        conditions = Conditions(
            player_wind=_WINDS.index(context.seat_wind), round_wind=_WINDS.index(context.round_wind)
        )
        for k in tenpai:
            evaluator = HandEvaluator(after[k], melds)
            waits = evaluator.get_waits()
            if not waits or (river | {k}).intersection(waits):
                continue
            # Plane 922 asks if at least one non-exhausted wait allows ron
            # without relying on riichi, tsumo or a situational bonus.
            x[922, k] = any(
                evaluator.calc(win_tile=unseen[wait][0], conditions=conditions).is_win
                for wait in waits
                if unseen[wait]
            )
    return tenpai


def _encode_snapshot(
    hand, context, indices, *, drawn=None, offered=None, seat=None, declared=False, after_call=False
):
    import numpy as np

    _validate(hand, "手牌")
    reaction = offered is not None
    if after_call and (not context.melds or drawn is not None or declared or reaction):
        raise ModelError("刚吃碰的舍牌窗口不能同时有摸牌、立直或待处理的来牌。")
    if reaction:
        if type(seat) is not int or seat not in (1, 2, 3) or drawn is not None or declared:
            raise ModelError("吃碰需要已确认的对方座位和来牌。")
    elif seat is not None or (drawn is not None and drawn not in hand):
        raise ModelError("当前摸牌与手牌不一致。")
    if not indices or any(type(i) is not int for i in indices) or len(set(indices)) != len(indices):
        raise ModelError("请提供不重复的可选动作。")
    if context.riichi[0]:
        raise ModelError("已立直时不对普通舍牌和吃碰排序。")
    exposed = [*context.indicators, *(t for row in context.rivers for t in row)]
    if reaction:
        exposed.append(offered)
    visible = exposed + context.melds
    _validate(visible, "桌面牌")
    ids, unseen = _inventory(hand + context.melds, exposed)
    size = len(hand)
    if size not in ((4, 7, 10, 13) if reaction else (2, 5, 8, 11, 14)) or len(ids) != 14 - int(reaction):
        raise ModelError("需要与手牌数量一致的全部吃碰面子。")
    melds = []
    x = np.zeros((934, 34), dtype=np.float32)
    for j in range(0, len(context.melds), 3):
        group = context.melds[j : j + 3]
        if not _fits_melds(group, 1):
            raise ModelError("无法确认副露分组。")
        kind = MeldType.Pon if len(set(map(_kind, group))) == 1 else MeldType.Chi
        melds.append(Meld(kind, ids[size + j : size + j + 3], True))
        # The rightmost group was called first on the player's screen.
        _tiles(x, 796 + 5 * ((len(context.melds) - j) // 3 - 1), group, meld=True)
    ids = ids[:size]
    _tiles(x, 0, hand)
    _tiles(x, 62, context.indicators)
    _table(x, context)
    bonuses = context.bonuses
    _rivers(x, context, bonuses, offered, seat)
    seen = hand + visible
    for name in seen:
        x[880, _kind(name)] += 0.25
    if context.indicators:

        def doras(tiles):
            return sum(bonuses[_kind(t)] + (t in _RED) for t in tiles)

        _number(x, 752, doras(hand + context.melds), 12, 3)
        _number(x, 764, 4 * len(context.indicators) + 3 - doras(seen), 23, 4)

    drawn_index = hand.index(drawn) if drawn is not None else None
    tenpai = _shape(x, ids, context, drawn_index, offered, melds, unseen, after_call)
    if reaction:
        target = _kind(offered)
        possible = {45}
        for action, i, j in _options(hand, offered, seat, {"chi", "pon"}):
            chi = 38 + sum(_kind(hand[t]) < target for t in (i, j))
            possible.add(41 if action == "pon" else chi)
        if not set(indices) <= possible or context.remaining == 0:
            raise ModelError("吃碰选项与来牌或座位不一致。")
        x[916, target] = 1
        x[917] = offered in _RED
        x[918] = bonuses[target] > 0
        for code in indices:
            if code != 45:
                x[925 + code - 38] = 1
    else:
        codes = {_RED.get(t, _kind(t)): _kind(t) for t in hand}
        if declared or 37 in indices:
            if (
                melds
                or not tenpai
                or (declared and 37 in indices)
                or (context.scores is not None and context.scores[0] < 1000)
                or (context.remaining is not None and context.remaining < 4)
            ):
                raise ModelError("当前画面不支持该立直决定。")
        for code in indices:
            if code == 37:
                x[924] = 1
            elif code in codes and (not declared or codes[code] in tenpai):
                x[919, codes[code]] = 1
            else:
                raise ModelError("舍牌选项不在当前可打牌中。")
        x[923] = declared
    mask = np.zeros(46, dtype=bool)
    mask[indices] = True
    return _Snapshot(x, mask)


def rank_snapshot(
    policy: MortalPolicy,
    hand: list[str],
    context: TableContext,
    indices: list[int],
    *,
    drawn: str | None = None,
    offered: str | None = None,
    seat: int | None = None,
    declared: bool = False,
    after_call: bool = False,
) -> list[tuple[int, float]]:
    """Return (Mortal action code, Q) in descending order for verified options.

    The draw is already in hand. A pending opponent discard is omitted from
    the river, but its final slot can still be supplied in river_slots.
    Only set after_call for a confirmed immediate chi/pon discard with
    kuikae already excluded from indices.
    """
    try:
        state = _encode_snapshot(
            hand,
            context,
            indices,
            drawn=drawn,
            offered=offered,
            seat=seat,
            declared=declared,
            after_call=after_call,
        )
        values = policy._evaluate(state, indices)
        return sorted(((i, float(values[i])) for i in indices), key=lambda pair: -pair[1])
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError("无法用当前画面完成 Mortal 推理。") from exc

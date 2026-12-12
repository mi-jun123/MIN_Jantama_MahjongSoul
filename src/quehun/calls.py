"""Conservative chi/pon choices from a confirmed discard and one seat's visible tiles."""

from collections import Counter
from itertools import combinations

from riichienv import calculate_shanten

from .analysis import DRAGONS, KINDS
from .context import TableContext, _fits_melds
from .hand import (
    _discarded_wait,
    _infer_call,
    _inventory,
    _retention,
    _validate,
    analyze_hand,
    validate_waiting_hand,
)

_SIMPLES = frozenset(k for k in range(27) if 0 < k % 9 < 8)
_ALL = frozenset(range(34))


def _options(hand: list[str], offered: str, seat: int, available: set[str]):
    """Keep different red-five choices, collapsing only identical copies."""
    target = KINDS[offered[:2]]
    seen = set()
    for i, j in combinations(range(len(hand)), 2):
        pair = tuple(sorted((hand[i], hand[j])))
        if pair in seen:
            continue
        seen.add(pair)
        low, middle, high = sorted((KINDS[pair[0][:2]], KINDS[pair[1][:2]], target))
        if low == high and "pon" in available:
            yield "pon", i, j
        elif (
            "chi" in available
            and seat == 3
            and high < 27
            and low // 9 == high // 9
            and low + 1 == middle == high - 1
        ):
            yield "chi", i, j


def _triplet_waits(fixed: list[int], remaining: list[int]) -> frozenset[int]:
    """Credit toitoi only on a direct pair or double-pair wait after pon."""
    if len(set(fixed[-3:])) != 1:  # The new call is a sequence.
        return frozenset()
    prior = Counter(fixed[:-3])
    if any(n not in (3, 4) for n in prior.values()):
        return frozenset()
    # Previous sets are flattened. 111222333m could be three identical chi.
    if any(k < 27 and k % 9 < 7 and k + 1 in prior and k + 2 in prior for k in prior):
        return frozenset()
    rest = {k: n for k, n in Counter(remaining).items() if n != 3}
    return frozenset(rest) if sorted(rest.values()) in ([1], [2, 2]) else frozenset()


def _route(
    fixed: list[int], remaining: list[int], table: TableContext
) -> tuple[str, frozenset[int]] | None:
    """Only credit routes supported by known tiles and confirmed winds."""

    def triplet(k: int) -> bool:
        return fixed.count(k) >= 3 or remaining.count(k) == 3

    if table.seat_wind and triplet(KINDS[table.seat_wind]):
        return ("连风牌（自风、场风）" if table.seat_wind == table.round_wind else "自风役牌"), _ALL
    if table.round_wind and triplet(KINDS[table.round_wind]):
        return "场风役牌", _ALL
    if any(triplet(k) for k in DRAGONS):
        return "三元役牌", _ALL
    kinds = set(fixed + remaining)
    suits = {k // 9 for k in kinds if k < 27}
    if len(suits) == 1:
        suit = suits.pop()
        return "染手路线", frozenset(k for k in _ALL if k >= 27 or k // 9 == suit)
    if kinds <= _SIMPLES:
        return "断幺路线", _SIMPLES
    if waits := _triplet_waits(fixed, remaining):
        return "对对和路线", waits
    return None


def _efficiency(ids: list[int], unseen: dict[int, list[int]], allowed=_ALL) -> tuple[int, int]:
    shanten = calculate_shanten(ids)
    count = sum(
        len(copies)
        for k, copies in unseen.items()
        if k in allowed and copies and calculate_shanten([*ids, copies[0]]) < shanten
    )
    return shanten, count


def advise_call(
    hand: list[str],
    offered: str,
    seat: int,
    context: TableContext | None = None,
    *,
    available: set[str] | None = None,
    options_out: list[dict] | None = None,
) -> dict | None:
    """Compare a legal post-call discard to passing on this opponent's tile.

    Seat order is next, opposite, previous (1, 2, 3). The offered tile must
    already be removed from the river, and melds describe our own prior sets.
    Direct improvements count unseen copies that preserve the proposed route.
    If requested, collect every viable continuation in the same rule order
    so a separate policy can compare distinct chi shapes and pon to passing.
    """
    validate_waiting_hand(hand)
    _validate([offered], "对方舍牌")
    if type(seat) is not int or seat not in (1, 2, 3):
        raise ValueError("舍牌座位应为下家、对家或上家（1、2、3）")
    if available is None:
        available = {"chi", "pon"}
    elif not isinstance(available, set) or not available <= {"chi", "pon"}:
        raise ValueError("可选动作仅支持吃和碰")
    table = context or TableContext()
    options = list(_options(hand, offered, seat, available))
    reply = dict(action="check", offered=offered, seat=seat, consumed=[], discard=None)
    try:
        _validate(table.visible, "桌面牌")
        combined, unseen = _inventory([*hand, offered], table.visible)
    except ValueError:
        return dict(reply, reason="可见牌冲突，请核对牌面。") if options else None
    if calculate_shanten(combined) == -1:
        return dict(reply, reason="可能和牌，先核对荣和、役种和振听。")
    if table.riichi[0] or not options:
        return None
    if table.remaining == 0:
        return dict(reply, reason="牌山已尽，不能吃碰，请先核对荣和。")
    slots = (13 - len(hand)) // 3
    if len(table.melds) < 3 * slots or not _fits_melds(table.melds, slots):
        return dict(reply, reason="本人副露缺失或不符，请核对。")

    ids = combined[:-1]
    base, baseline = _efficiency(ids, unseen)
    reply.update(action="pass", pass_shanten=base, pass_ukeire=baseline)
    if base == 0 and baseline:
        return dict(reply, reason="已有听牌形，先核对役种。")
    threats = table.opponents
    river = {KINDS[t[:2]] for t in table.rivers[0]}
    bonuses = table.bonuses
    best = None
    best_key = None
    eligible = []
    has_discard = has_route = False
    for action, i, j in options:
        consumed = [hand[i], hand[j]]
        fixed = [KINDS[t[:2]] for t in [*table.melds, *consumed, offered]]
        left = [t for n, t in enumerate(hand) if n not in (i, j)]
        rest = [t for n, t in enumerate(ids) if n not in (i, j)]
        inferred = _infer_call(left, hand, table.visible)
        if not inferred:
            continue
        blocked = inferred[0]
        own = Counter(t // 4 for t in rest)
        for discard, index in {name: n for n, name in enumerate(left)}.items():
            kind = rest[index] // 4
            if kind in blocked:
                continue
            has_discard = True
            after = rest[:index] + rest[index + 1 :]
            route = _route(fixed, [t // 4 for t in after], table)
            if not route:
                continue
            has_route = True
            label, allowed = route
            shanten, ukeire = _efficiency(after, unseen, allowed)
            if not ukeire or shanten > base:
                continue
            if shanten == base and (not slots or ukeire <= baseline):
                continue
            if shanten == 0 and _discarded_wait(after, river | {kind}):
                continue
            if threats and (shanten != 0 or any(kind not in row for row in threats.values())):
                continue
            loss = bonuses[kind] + discard.endswith("r")
            key = (shanten, -ukeire, loss, _retention(kind, own), kind, action, sorted(consumed))
            if options_out is not None or best_key is None or key < best_key:
                stage = "听牌" if shanten == 0 else f"{shanten} 向听"
                reason = f"{label}，{stage}，最多 {ukeire} 张进张。"
                if loss:
                    reason += "会打出宝牌。"
                candidate = dict(
                    reply,
                    action=action,
                    consumed=consumed,
                    discard=discard,
                    shanten=shanten,
                    ukeire=ukeire,
                    reason=reason,
                )
                if options_out is not None:
                    eligible.append((key, candidate))
                if best_key is None or key < best_key:
                    best_key, best = key, candidate
    if options_out is not None:
        options_out.extend(item for _, item in sorted(eligible, key=lambda pair: pair[0]))
    if best:
        return best
    if not has_discard:
        return None
    if not has_route:
        return dict(reply, reason="吃碰后未确认有役路线。")
    if threats:
        return dict(reply, reason="有人立直，未找到兼顾现物的听牌方案。")
    return dict(reply, reason="吃碰后未见稳妥的牌效提升。")


def analyze_discard(
    hand: list[str],
    previous: list[str] | None,
    context: TableContext | None,
    *,
    candidate_limit: int | None = 3,
) -> dict:
    """Keep the same viable routes on both sides of a visible call.

    Without a complete newest group the previous hand can still establish
    kuikae, but cannot tell us which outside tile (or red five) was called.
    """
    result = analyze_hand(hand, previous=previous, context=context, candidate_limit=None)
    candidates = result["candidates"]
    if (
        previous
        and result["call_limits"]
        and candidates
        and result["context_used"]
        and context
        and len(context.melds) == 14 - len(hand)
    ):
        spent = Counter(previous) - Counter(hand)
        newest = Counter(context.melds[:3])
        if spent.total() == 2 and spent <= newest and _fits_melds(context.melds[:3], 1):
            offered = next((newest - spent).elements())
            before = context.model_copy(update={"melds": context.melds[3:]})
            action = "pon" if len({t[:2] for t in newest}) == 1 else "chi"
            options = []
            # A pon has identical rule follow-ups in every direction. No
            # guessed seat or synthetic event enters the model features.
            advise_call(previous, offered, 3, before, available={action}, options_out=options)
            viable = {option["discard"] for option in options if Counter(option["consumed"]) == spent}
            compatible = [item for item in candidates if item["tile"] in viable]
            if compatible:
                candidates = compatible
    result["candidates"] = candidates[:candidate_limit]
    return result

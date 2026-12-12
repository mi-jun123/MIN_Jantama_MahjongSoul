"""Four-player discard ranking using the hand and optional public observations."""

from collections import Counter

from riichienv import calculate_shanten

from .analysis import KINDS
from .context import TableContext, safety_label
from .game import tile, tile_name
from .open_yaku import open_sets, ordinary_ron

_FACES = tuple(KINDS)
_DECK = tuple(tile(i) for i in range(136))
_COPIES = {name: tuple(i for i, t in enumerate(_DECK) if t == name) for name in set(_DECK)}


def _validate(tiles: list[str], label: str) -> None:
    if not isinstance(tiles, list):
        raise ValueError(f"{label}应为牌的列表")
    for i, name in enumerate(tiles, 1):
        if not isinstance(name, str) or name not in _COPIES:
            raise ValueError(f"{label}第 {i} 张牌的编码无效，请用 1m、5pr 或 E 等牌名")


def _inventory(hand: list[str], visible: list[str]) -> tuple[list[int], dict[int, list[int]]]:
    # Consume actual copies, including the sole red five in each suit. The
    # discarded tile remains known and must never reappear among unseen draws.
    used = Counter()
    ids = []
    for name in hand + visible:
        if used[name] == len(_COPIES[name]):
            raise ValueError(
                f"手牌和可见牌中的{tile_name(name)}过多，每种四张，五万、五筒、五索各含一张赤五"
            )
        ids.append(_COPIES[name][used[name]])
        used[name] += 1
    seen = set(ids)
    unseen = {k: [] for k in range(34)}
    for physical in range(136):
        if physical not in seen:
            unseen[physical // 4].append(physical)
    return ids[: len(hand)], unseen


def validate_waiting_hand(hand: list[str]) -> None:
    """An overcount must not become the baseline for the next call."""
    _validate(hand, "手牌")
    if len(hand) not in (1, 4, 7, 10, 13):
        raise ValueError("等待摸牌时手牌应有 13、10、7、4 或 1 张")
    _inventory(hand, [])


def _infer_call(
    hand: list[str], previous: list[str] | None, visible: list[str]
) -> tuple[list[int], dict[int, list[int]], str] | None:
    """Deduce kuikae from two removed tiles. Never guess a two-sided call."""
    if not isinstance(previous, list) or len(previous) != len(hand) + 2 or len(previous) > 13:
        return None
    try:
        _validate(previous, "上次手牌")
        # The previous hand already includes the consumed pair, red fives intact.
        _, unseen = _inventory(previous, visible)
    except ValueError:
        return None
    removed = list((Counter(previous) - Counter(hand)).elements())
    if len(removed) != 2:  # Any newly appearing face makes this transition ambiguous.
        return None
    left, right = sorted(KINDS[name[:2]] for name in removed)
    if left == right:
        blocked = [left]
        action = "碰"
    elif right < 27 and left // 9 == right // 9 and right - left in (1, 2):
        action = "吃"
        if right - left == 2:
            blocked = [left + 1]
        else:
            # Both possible ends are forbidden regardless of which one was called.
            blocked = [k for k in (left - 1, right + 1) if k // 9 == left // 9]
    else:
        return None
    if not any(unseen[k] for k in blocked):
        return None  # No physical copy was available to call.
    if len(blocked) == 1:
        # One less unseen copy, with no claim about the called five's colour.
        unseen[blocked[0]].pop()
    names = "、".join(tile_name(_FACES[k]) for k in blocked)
    return blocked, unseen, f"推断刚{action}牌，食替禁打{names}。"


def _retention(kind: int, own: Counter[int]) -> tuple:
    """On an efficiency tie, keep connected and central tiles."""
    honor = kind >= 27
    isolated = own[kind] == 1 and (
        honor or not any(n // 9 == kind // 9 and n != kind and abs(n - kind) <= 2 for n in own)
    )
    return not isolated, not honor, 4 - abs(kind % 9 - 4) if not honor else 0


def _context_inventory(
    hand: list[str],
    visible: list[str],
    previous: list[str] | None,
    blocked: list[int],
    table: TableContext,
) -> dict[int, list[int]]:
    extras = [*visible, *table.visible]
    _validate(extras, "桌面牌")
    _, unseen = _inventory(hand, extras)
    includes_call = table.includes_call(hand, previous, blocked)
    if blocked and not includes_call:
        inferred = _infer_call(hand, previous, extras)
        if not inferred:
            raise ValueError("桌面牌与刚吃碰的牌冲突")
        unseen = inferred[1]
    return unseen


def validate_observation(hand: list[str], table: TableContext) -> None:
    """Check an independent observation against an already validated hand."""
    _context_inventory(hand, [], None, [], table)


def _discarded_wait(after: list[int], river: set[int]) -> bool:
    # A discarded wait causes furiten even if all copies of that wait are out.
    for k in river:
        copy = next((i for i in range(4 * k, 4 * k + 4) if i not in after), None)
        if copy is not None and calculate_shanten([*after, copy]) == -1:
            return True
    return False


def analyze_hand(
    hand: list[str],
    *,
    visible: list[str] | None = None,
    dora: list[str] | None = None,
    safe: list[str] | None = None,
    previous: list[str] | None = None,
    context: TableContext | None = None,
    candidate_limit: int | None = 3,
) -> dict:
    """Rank discards from the concealed tiles in screen order.

    Include exposed sets, indicators and discards once each in visible.
    If previous is the stable waiting hand immediately before a call, omit
    that latest meld from visible. Its known tiles are counted automatically.
    Optional context supplies additional visible tiles, in seat order. Its
    melds may include the most recent call. Do not repeat them in visible.
    Actual dora faces and confirmed genbutsu are labels, not extra copies.
    Candidate safe_seats lists only riichi opponents with matching discards
    in their own rivers (1 next, 2 opposite, 3 previous).
    Improvement counts combine ordinary and red fives under the ordinary face.
    For fully observed open tenpai without riichi threats, ron_priority is 2
    for a confirmed ordinary yaku, 1 for uncertainty and 0 for no known ron
    route (including visible discard furiten or no unseen waits).
    """
    _validate(hand, "手牌")
    if len(hand) not in (14, 11, 8, 5, 2):
        raise ValueError("请在轮到舍牌时输入手牌，不含固定面子，应有 14、11、8、5 或 2 张")
    for names, label in ((visible, "可见牌"), (dora, "宝牌"), (safe, "现物")):
        if names is not None:
            _validate(names, label)
    ids, unseen = _inventory(hand, visible or [])
    bonuses = Counter(KINDS[t[:2]] for t in dora or [])
    genbutsu = {KINDS[t[:2]] for t in safe or []}
    inferred = _infer_call(hand, previous, visible or [])
    blocked = []
    note = ""
    if inferred:
        blocked, unseen, note = inferred
    elif previous is not None:
        note = "前后手牌不符，未核对食替。"
    elif len(hand) < 14:
        note = "未核对食替。"

    threats: dict[int, set[int]] = {}
    own_river = set()
    own_riichi = context is not None and context.riichi[0]
    used = False
    if context is not None and context.observed:
        try:
            unseen = _context_inventory(hand, visible or [], previous, blocked, context)
        except ValueError:
            # Seatless marks cannot replace a rejected riichi observation.
            genbutsu.clear()
            note += "桌面信息冲突，已忽略额外可见牌和现物标记。"
        else:
            used = True
            bonuses |= context.bonuses
            threats = context.opponents
            own_river = {KINDS[t[:2]] for t in context.rivers[0]}
            note += context.bonus_note
    meta = {"call_limits": [_FACES[k] for k in blocked], "context_used": used}
    # A chi or pon is followed by a compulsory discard, even when those
    # remaining tiles happen to form a complete shape.
    if not inferred and calculate_shanten(ids) == -1:
        return {
            "status": "complete",
            "candidates": [],
            **meta,
            "note": note + "已成和牌形，请按实际役种和桌面提示确认能否和牌。",
        }
    if own_riichi:
        return {
            "status": "checking",
            "candidates": [],
            **meta,
            "note": note + "本人已立直，请按桌面允许的动作操作。",
        }

    own = Counter(t // 4 for t in ids)
    forms = []
    if used and context and context.melds and not threats and not genbutsu:
        physical, _ = _inventory(hand + context.melds, [])
        forms = open_sets(physical[len(hand) :], (14 - len(hand)) // 3)
    safe_seats = {k: [seat for seat, river in threats.items() if k in river] for k in own}
    coverage = {k: len(safe_seats[k]) if threats else int(k in genbutsu) for k in own}
    # Equal copies give the same shape. Point to the rightmost matching slot,
    # without assuming that slot is the drawn tile. Red fives stay distinct.
    slots = {name: i for i, name in enumerate(hand)}
    candidates = []
    for name, i in slots.items():
        kind = ids[i] // 4
        if kind in blocked:
            continue
        after = ids[:i] + ids[i + 1 :]
        shanten = calculate_shanten(after)
        improvements = [
            {"tile": _FACES[k], "count": len(copies)}
            for k, copies in unseen.items()
            if copies and calculate_shanten([*after, copies[0]]) < shanten
        ]
        ukeire = sum(x["count"] for x in improvements)
        stage = "听牌" if shanten == 0 else f"{shanten} 向听"
        reason = (
            f"{stage}，{len(improvements)} 种进张，最多 {ukeire} 张。"
            if ukeire
            else f"{stage}，直接进张均已见到。"
        )
        safety = safety_label(safe_seats[kind], len(threats))
        if not threats and kind in genbutsu:
            safety = "已标记为现物"
        if safety:
            reason += safety + "。"
        furiten = (
            shanten == 0 and bool(own_river or inferred) and _discarded_wait(after, own_river | {kind})
        )
        if furiten:
            reason += "所听牌含本人舍牌，注意振听。"
        priority = None
        if shanten == 0 and forms:
            if furiten:
                priority = 0
            else:
                wins = [unseen[KINDS[item["tile"]]][0] for item in improvements]
                priority, detail = ordinary_ron(after, forms, wins, context)
                reason += detail
        if bonuses[kind] or name.endswith("r"):
            reason += "会打出宝牌。"
        candidates.append(
            dict(
                index=i,
                tile=name,
                shanten=shanten,
                ukeire=ukeire,
                improvements=improvements,
                reason=reason,
                safety=safety,
                safe_seats=safe_seats[kind].copy(),
                **({"ron_priority": priority} if priority is not None else {}),
            )
        )

    if not candidates:
        return {"status": "checking", "candidates": [], **meta, "note": note}
    # Match the local rule policy's conservative fallback for distant hands.
    defend = min(c["shanten"] for c in candidates) >= 2 and any(
        coverage[k] for k in own if k not in blocked
    )

    def order(c: dict) -> tuple:
        kind = ids[c["index"]] // 4
        return (
            -coverage[kind] if defend else 0,
            c["ukeire"] == 0,
            c["shanten"],
            -c.get("ron_priority", 1),
            -c["ukeire"],
            -coverage[kind],
            bonuses[kind] + c["tile"].endswith("r"),
            _retention(kind, own),
            kind,
        )

    if any("ron_priority" in c for c in candidates):
        note += "进张为牌形未见上限，仅核对普通荣和与已见舍牌振听。"
    else:
        note += "进张为未见上限，未核实役种和全部振听条件。"
    if len(hand) < 14:
        note += f"按 {(14 - len(hand)) // 3} 组固定面子计算。"
    if threats:
        note += f"{len(threats)} 家立直，仅核对各自牌河。"
    if defend:
        note += "距离听牌较远，优先打现物。"
    if not threats:
        note += "现物仅针对对应立直家。" if genbutsu else "未评估放铳风险。"
    return {
        "status": "ready",
        "candidates": sorted(candidates, key=order)[:candidate_limit],
        **meta,
        "note": note,
    }

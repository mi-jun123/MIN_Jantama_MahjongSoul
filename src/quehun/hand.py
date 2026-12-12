"""Hand-only four-player tile efficiency. No table state or live-wall assumptions."""

from collections import Counter

from riichienv import calculate_shanten

from .analysis import KINDS
from .game import tile, tile_name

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


def _retention(kind: int, own: Counter[int]) -> tuple:
    """On an efficiency tie, keep connected and central tiles."""
    honor = kind >= 27
    isolated = own[kind] == 1 and (
        honor or not any(n // 9 == kind // 9 and n != kind and abs(n - kind) <= 2 for n in own)
    )
    return not isolated, not honor, 4 - abs(kind % 9 - 4) if not honor else 0


def analyze_hand(
    hand: list[str],
    *,
    visible: list[str] | None = None,
    dora: list[str] | None = None,
    safe: list[str] | None = None,
) -> dict:
    """Rank discards from the concealed tiles in screen order.

    Include exposed sets, indicators and discards once each in visible.
    Actual dora faces and confirmed genbutsu are labels, not extra copies.
    Improvement counts combine ordinary and red fives under the ordinary face.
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
    if calculate_shanten(ids) == -1:
        return {
            "status": "complete",
            "candidates": [],
            "note": "已成和牌形，请按实际役种和桌面提示确认能否和牌。",
        }

    own = Counter(t // 4 for t in ids)
    # Equal copies give the same shape. Point to the rightmost matching slot,
    # without assuming that slot is the drawn tile. Red fives stay distinct.
    slots = {name: i for i, name in enumerate(hand)}
    candidates = []
    for name, i in slots.items():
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
        kind = ids[i] // 4
        if kind in genbutsu:
            reason += "已标记为现物。"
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
            )
        )

    # Match the local rule policy's conservative fallback for distant hands.
    defend = min(c["shanten"] for c in candidates) >= 2 and bool(genbutsu.intersection(own))

    def order(c: dict) -> tuple:
        kind = ids[c["index"]] // 4
        return (
            defend and kind not in genbutsu,
            c["ukeire"] == 0,
            c["shanten"],
            -c["ukeire"],
            kind not in genbutsu,
            bonuses[kind] + c["tile"].endswith("r"),
            _retention(kind, own),
            kind,
        )

    note = "进张以未见张数为上限，未判断役种、振听或舍牌限制。"
    if len(hand) < 14:
        note += f"按 {(14 - len(hand)) // 3} 组固定面子计算，仅扣除已录入的牌。"
    if defend:
        note += "距离听牌较远，优先打现物。"
    note += "现物仅针对对应立直家。" if genbutsu else "未评估放铳风险。"
    return {"status": "ready", "candidates": sorted(candidates, key=order)[:3], "note": note}

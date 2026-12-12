"""Conditional riichi guidance for one proposed closed-hand discard."""

from collections import Counter

from riichienv import calculate_shanten

from .analysis import KINDS, ORPHANS
from .context import TableContext
from .hand import _discarded_wait, _inventory, _validate


def advise_riichi(hand: list[str], candidate: dict, context: TableContext | None = None) -> dict | None:
    """Evaluate the selected discard, never infer that the button is available.

    The sidebar cannot certify legal actions, points, the live wall or a
    damaten yaku. Unseen counts are upper bounds. Only give a positive lean
    for multiple waits with more unseen tiles than any one face could have.
    """
    if len(hand) != 14 or candidate.get("shanten") != 0:
        return None
    if context and (context.melds or context.riichi[0]):
        return None
    index = candidate.get("index")
    if type(index) is not int or not 0 <= index < 14 or hand[index] != candidate.get("tile"):
        return None
    try:
        _validate(hand, "手牌")
        ids, unseen = _inventory(hand, [])
    except ValueError:
        return None
    after = ids[:index] + ids[index + 1 :]
    if calculate_shanten(ids) == -1 or calculate_shanten(after) != 0:
        return None

    def advice(action: str, reason: str) -> dict:
        return {"action": action, "discard": hand[index], "reason": reason + "仅在游戏允许立直时参考。"}

    if context:
        if context.scores is not None and context.scores[0] < 1000:
            return advice("hold", "点数不足 1000 点，不能立直。")
        if context.remaining is not None and context.remaining < 4:
            return advice("hold", "牌山不足 4 张，不能立直。")
        try:
            _validate(context.visible, "桌面牌")
            _, unseen = _inventory(hand, context.visible)
        except ValueError:
            return advice("check", "桌况与手牌冲突，请先校正。")
        # Improvements omit exhausted waits. A discarded red or ordinary
        # five still makes the entire wait furiten even if all four are out.
        own_river = {KINDS[t[:2]] for t in context.rivers[0]}
        if _discarded_wait(after, own_river):
            return advice("hold", "本人舍过所听牌，存在振听风险，优先考虑换听。")

    # Keep extra visible information already reflected in the candidate.
    # If a newer table observation was supplied, it can only reduce the cap.
    remaining = [
        min(item["count"], len(unseen[KINDS[item["tile"][:2]]])) for item in candidate["improvements"]
    ]
    count = min(candidate["ukeire"], sum(remaining))
    kinds = sum(n > 0 for n in remaining)
    if not count:
        return advice("hold", "所听牌均已见尽，保留换听机会。")
    shape = Counter(t // 4 for t in after)
    # A terminal/honor-only seven-pairs or four-triplet hand is not kokushi.
    if len(shape) >= 12 and shape.keys() <= ORPHANS:
        return advice("hold", "国士无双听牌，优先隐藏听口。")
    opponents = context.opponents if context else {}
    if len(opponents) >= 2:
        return advice("hold", f"{len(opponents)} 家立直，优先保留防守选择。")
    if opponents:
        river = next(iter(opponents.values()))
        if ids[index] // 4 not in river:
            return advice("hold", "宣言牌未确认为立直家现物，先核对舍牌风险。")
        return advice("check", "宣言牌是立直家现物，追立后仍有放铳风险。")
    if count == 1:
        return advice("hold", "仅 1 张待牌未见，保留换听机会。")
    if kinds == 1 and sum(n == 2 for n in shape.values()) == 6:
        return advice("check", f"七对子单骑，至多 {count} 张未见，先核对振听。")
    if kinds == 1 or count <= 4:
        return advice("check", f"听口较窄，至多 {count} 张未见，先核对振听与改良机会。")
    return advice("riichi", f"听 {kinds} 种，至多 {count} 张未见，先核对振听和对手立直。")

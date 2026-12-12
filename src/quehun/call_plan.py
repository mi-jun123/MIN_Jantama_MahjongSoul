"""Stateless what-if advice for an observed waiting hand."""

from .calls import _options, advise_call
from .context import TableContext, _fits_melds
from .game import tile
from .hand import _inventory, _validate, validate_waiting_hand


def plan_calls(hand: list[str], context: TableContext | None = None) -> dict:
    """Return one decision per unseen face and action, before any actual offer.

    Chi always refers to the previous seat (3). A pon is identical for all
    opponents, represented once by seat 1. The caller still has to match an
    actual discard and prompt before presenting a decision as actionable.
    """
    validate_waiting_hand(hand)
    table = context or TableContext()
    if table.riichi[0]:
        return {"status": "locked", "options": []}
    if len(hand) == 1 or table.remaining == 0:
        return {"status": "unavailable", "options": []}
    try:
        visible = table.visible
        _validate(visible, "桌面牌")
        _, unseen = _inventory(hand, visible)
    except ValueError:
        return {"status": "check", "options": []}
    slots = (13 - len(hand)) // 3
    if not _fits_melds(table.melds, slots):
        return {"status": "check", "options": []}
    missing = len(table.melds) < 3 * slots
    options = []
    for copies in unseen.values():
        if not copies:
            continue
        # Red and ordinary fives can complete the same shapes. Enumerate
        # their distinct consumption patterns once, then score each face.
        groups = {"chi": [], "pon": []}
        for kind, i, j in _options(hand, tile(copies[0]), 3, {"chi", "pon"}):
            groups[kind].append([hand[i], hand[j]])
        for offered in sorted({tile(t) for t in copies}):
            for kind, pairs in groups.items():
                if not pairs:
                    continue
                seat = 3 if kind == "chi" else 1
                advice = advise_call(hand, offered, seat, table, available={kind})
                if advice:
                    options.append({**advice, "kind": kind, "combinations": pairs})
    status = "check" if missing else "ready" if options else "unavailable"
    return {"status": status, "options": options}

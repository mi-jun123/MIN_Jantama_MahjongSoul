"""Check ordinary ron on complete visible sets, without assuming special win events."""

from collections.abc import Iterator
from itertools import product

from riichienv import Conditions, HandEvaluator, Meld, MeldType

from .context import TableContext
from .game import tile, tile_name


def _groups(ids: list[int], slots: int) -> Iterator[list[Meld]]:
    """The public API flattens sets. Retain every compatible division and kan type."""
    if not 3 * slots <= len(ids) <= 4 * slots:
        return
    if not slots:
        yield []
        return
    first = ids[0] // 4
    choices = [(MeldType.Pon, [first] * 3)]
    if first < 27 and first % 9 <= 6:
        choices.append((MeldType.Chi, [first, first + 1, first + 2]))
    if len(ids) > slots * 3:
        choices.extend((kind, [first] * 4) for kind in (MeldType.Ankan, MeldType.Daiminkan))
    for kind, faces in choices:
        rest = ids.copy()
        group = []
        for face in faces:
            copy = next((t for t in rest if t // 4 == face), None)
            if copy is None:
                break
            group.append(copy)
            rest.remove(copy)
        else:
            meld = Meld(kind, group, kind != MeldType.Ankan)
            for tail in _groups(rest, slots - 1):
                yield [meld, *tail]


def open_sets(ids: list[int], slots: int) -> list[list[Meld]]:
    """Do not treat three quads as four complete sets on an ambiguous short hand."""
    if not slots or next(_groups(sorted(ids), slots - 1), None) is not None:
        return []
    return list(_groups(sorted(ids), slots))


def ordinary_ron(
    after: list[int], forms: list[list[Meld]], wins: list[int], table: TableContext
) -> tuple[int, str]:
    """Use one actual remaining copy per wait. Bonuses alone cannot establish a yaku."""
    if not wins:
        return 0, ""
    winds = "ESWN"
    conditions = [
        Conditions(player_wind=winds.index(seat), round_wind=winds.index(round_wind))
        for seat, round_wind in product(table.seat_wind or winds, table.round_wind or winds)
    ]
    checks = [HandEvaluator(after, group) for group in forms]
    valid = []
    uncertain = False
    for win in wins:
        # All situational bonuses are off. Unknown winds, grouping and the
        # exposure of a quad must agree before a positive or negative claim.
        outcomes = {
            check.calc(win_tile=win, conditions=condition).is_win
            for check in checks
            for condition in conditions
        }
        if outcomes == {True}:
            valid.append(tile_name(tile(win)[:2]))
        elif outcomes != {False}:
            uncertain = True
    if valid:
        if len(valid) == len(wins):
            return 2, "普通荣和有役。"
        names = "、".join(valid) if len(valid) <= 2 else f"{len(valid)} 种待牌"
        return 2, f"普通荣和仅确认{names}有役。"
    if uncertain:
        return 1, "普通荣和役种待核对。"
    return 0, "所列待牌普通荣和无役。"

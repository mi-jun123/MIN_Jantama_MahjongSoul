"""Optional, per-request public table observations for the live sidebar."""

from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .analysis import KINDS, dora_kind
from .game import tile_name

_FACES = tuple(KINDS)
_SEATS = ("本人", "下家", "对家", "上家")
River = Annotated[list[str], Field(max_length=136)]
Wind = Literal["E", "S", "W", "N"]
Score = Annotated[int, Field(ge=-1_000_000, le=1_000_000, multiple_of=100)]
RiverSlots = Annotated[list[Annotated[int, Field(ge=0, le=17)]], Field(max_length=18)]


def _fits_melds(tiles: list[str], slots: int) -> bool:
    """Verify an unordered collection of complete calls, including quads."""
    if not tiles:
        return True
    if slots <= 0 or len(tiles) > slots * 4:
        return False
    first = min(tiles, key=lambda t: KINDS[t[:2]])
    kind = KINDS[first[:2]]
    groups = [[kind] * 3, [kind] * 4]
    if kind < 27 and kind % 9 < 7:
        groups.append([kind, kind + 1, kind + 2])
    for group in groups:
        remaining = tiles.copy()
        for k in group:
            name = next((t for t in remaining if KINDS[t[:2]] == k), None)
            if name is None:
                break
            remaining.remove(name)
        else:
            if _fits_melds(remaining, slots - 1):
                return True
    return False


class TableContext(BaseModel):
    """Seat order: self, next, opposite, previous. Rivers omit called discards."""

    model_config = ConfigDict(strict=True, extra="forbid")
    indicators: list[str] = Field(default_factory=list, max_length=5)
    rivers: list[River] = Field(default_factory=lambda: [[], [], [], []], min_length=4, max_length=4)
    riichi: list[bool] = Field(default_factory=lambda: [False] * 4, min_length=4, max_length=4)
    melds: list[str] = Field(default_factory=list, max_length=16)
    seat_wind: Wind | None = None
    round_wind: Wind | None = None
    scores: list[Score] | None = Field(default=None, min_length=4, max_length=4)
    remaining: int | None = Field(default=None, ge=0, le=70)
    kyoku: int | None = Field(default=None, ge=1, le=4)
    river_slots: list[RiverSlots] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def check_slots(self):
        if self.river_slots is not None:
            for row, slots in zip(self.rivers, self.river_slots, strict=True):
                if len(slots) != len(row) or slots != sorted(set(slots)):
                    raise ValueError("牌河格位必须和对应牌河逐一匹配且严格递增")
        return self

    @property
    def observed(self) -> bool:
        return bool(
            self.visible
            or any(self.riichi)
            or self.seat_wind
            or self.round_wind
            or self.scores
            or self.kyoku
            or self.remaining is not None
        )

    @property
    def visible(self) -> list[str]:
        return [*self.indicators, *(t for river in self.rivers for t in river), *self.melds]

    @property
    def bonuses(self) -> Counter[int]:
        # Only the indicator is physically visible. Repeated indicators stack.
        return Counter(dora_kind(KINDS[t[:2]] * 4) for t in self.indicators)

    @property
    def bonus_note(self) -> str:
        if not self.indicators:
            return ""
        names = [tile_name(_FACES[k]) + (f"×{n}" if n > 1 else "") for k, n in self.bonuses.items()]
        return "宝牌" + "、".join(names) + "。"

    def includes_call(self, hand: list[str], previous: list[str] | None, limits: list[int]) -> bool:
        """Deduct an inferred call only if absent from the supplied own melds."""
        slots = (14 - len(hand)) // 3
        if limits and previous:
            spent = Counter(previous) - Counter(hand)
            known = Counter(self.melds)
            if spent <= known:
                rest = list((known - spent).elements())
                for i, name in enumerate(rest):
                    if KINDS[name[:2]] in limits and _fits_melds(rest[:i] + rest[i + 1 :], slots - 1):
                        return True
            slots -= 1
        if not _fits_melds(self.melds, slots):
            raise ValueError("副露与手牌张数或刚吃碰的牌不符")
        return False

    @property
    def opponents(self) -> dict[int, set[int]]:
        # Do not infer post-riichi passes from rivers lacking event order.
        return {
            seat: {KINDS[name[:2]] for name in self.rivers[seat]}
            for seat in range(1, 4)
            if self.riichi[seat]
        }


def safety_label(safe_seats: list[int], threats: int) -> str:
    if not threats:
        return ""
    if not safe_seats:
        return "未确认是立直家现物"
    if len(safe_seats) == threats:
        return "立直家现物" if threats == 1 else f"对 {threats} 家立直均为现物"
    names = "、".join(_SEATS[seat] for seat in safe_seats)
    return f"仅对{names}为现物（{len(safe_seats)}/{threats}）"

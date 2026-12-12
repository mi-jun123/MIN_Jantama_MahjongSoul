"""CPU features for one validated seat-visible decision. See docs/features.md."""

from __future__ import annotations

from collections import Counter
from typing import NamedTuple

import numpy as np
from riichienv import calculate_shanten

from ..analysis import DRAGONS, KINDS, dora_kind
from .dataset import validate_input

FEATURE_VERSION = "visible-v1"
STATE_SIZE = 640
ACTION_SIZE = 128
ACTION_TYPES = (
    "dahai",
    "reach",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "kakan",
    "tsumo",
    "ron",
    "none",
    "ryukyoku",
)
_WINDS = "ESWN"
_RED = ("5mr", "5pr", "5sr")
_CALLS = ("chi", "pon", "daiminkan")
_KANS = ("ankan", "kakan", "daiminkan")


def _kind(tile: str) -> int:
    return KINDS[tile[:2]]


def _red(tile: str | None) -> bool:
    return tile in _RED


def _unit(value: int, scale: int) -> float:
    return max(-1.0, min(1.0, value / scale))


def _physical(faces: tuple[int, ...]) -> list[int]:
    # Shanten depends on faces only. Use distinct copy numbers for repeats.
    counts = [0] * 34
    ids = []
    for face in faces:
        ids.append(4 * face + counts[face])
        counts[face] += 1
    return ids


class _Shape(NamedTuple):
    distance: int
    outs: int
    width: int
    waits: set[int]


class _Move(NamedTuple):
    shape: _Shape
    furiten: bool
    kept: int
    safe: int


class _Decision:
    """All temporary state and duplicate-discard work live for one encode call."""

    def __init__(self, data: dict):
        self.data = data
        self.hand = data["hand"]
        self.counts = Counter(map(_kind, self.hand))
        self.dora = Counter(dora_kind(4 * _kind(t)) for t in data["indicators"])
        self.melds = [[t for group in row for t in group["tiles"]] for row in data["melds"]]
        self.rivers = [{_kind(d["tile"]) for d in row} for row in data["rivers"]]
        self.threats = [s for s in range(1, 4) if data["riichi"][s]]
        self.value = {*DRAGONS, _kind(data["seat_wind"]), _kind(data["round_wind"])}
        self.seen = [*self.hand, *data["indicators"]]
        for river, exposed in zip(data["rivers"], self.melds, strict=True):
            self.seen.extend(d["tile"] for d in river if not d["called"])
            self.seen.extend(exposed)
        self.visible = Counter(map(_kind, self.seen))
        self.bonus = sum(self._bonus(t) for t in self.hand + self.melds[0])
        self.shapes: dict[tuple[int, ...], _Shape] = {}

    def _bonus(self, tile: str) -> int:
        return self.dora[_kind(tile)] + _red(tile)

    def state(self) -> np.ndarray:
        data = self.data
        x = np.zeros(STATE_SIZE, np.float32)
        planes = x[:578].reshape(17, 34)
        for face, count in self.counts.items():
            planes[0, face] = count / 4
        if data["drawn"]:
            planes[1, _kind(data["drawn"])] = 1
        for face, count in self.visible.items():
            planes[2, face] = count / 4
        for tile in data["indicators"]:
            planes[3, _kind(tile)] += 0.25
        for face, count in self.dora.items():
            planes[4, face] = count / 4
        for seat, river in enumerate(data["rivers"]):
            for i, item in enumerate(river):
                face = _kind(item["tile"])
                planes[5 + seat, face] += 0.25
                planes[13 + seat, face] = 1 / (len(river) - i)
            for tile in self.melds[seat]:
                planes[9 + seat, _kind(tile)] += 0.25
        x[578 + data["seat"]] = 1
        x[582 + _WINDS.index(data["seat_wind"])] = 1
        x[586 + _WINDS.index(data["round_wind"])] = 1
        x[590 + data["kyoku"] - 1] = 1
        x[594:598] = (
            _unit(data["honba"], 10),
            _unit(data["kyotaku"], 10),
            data["remaining"] / 70,
            data["declaring"],
        )
        scores = data["scores"]
        x[598:602] = [_unit(s, 100000) for s in scores]
        x[602:605] = [_unit(scores[0] - s, 50000) for s in scores[1:]]
        # Ties use original seat order, even though scores are viewer-relative.
        order = sorted(range(4), key=lambda i: (-scores[i], (data["seat"] + i) % 4))
        x[605:609] = [1 - order.index(i) / 3 for i in range(4)]
        x[609:613], x[613:617] = data["riichi"], data["riichi_accepted"]
        last = data["last_discard"]
        if last:
            x[617 + last["seat"] - 1] = 1
        x[620:623] = [t in self.hand for t in _RED]
        x[623:626] = [t in self.seen for t in _RED]
        x[626:630] = [len(groups) / 4 for groups in data["melds"]]
        x[630:634] = [_unit(len(row), 24) for row in data["rivers"]]
        x[634:636] = _red(data["drawn"]), bool(last and _red(last["tile"]))
        x[636] = all(m["type"] == "ankan" for m in data["melds"][0])
        x[637:639] = _unit(self.bonus, 16), len(self.threats) / 3
        x[639] = (calculate_shanten(_physical(tuple(map(_kind, self.hand)))) + 1) / 9
        return x

    def _shape(self, tiles: list[str]) -> _Shape:
        key = tuple(sorted(map(_kind, tiles)))
        if key in self.shapes:
            return self.shapes[key]
        ids = _physical(key)
        distance = calculate_shanten(ids)
        waits = set()
        outs = width = 0
        for k in range(34):
            # Exhausted waits can still make a tenpai hand furiten.
            left = 4 - self.visible[k]
            if not left and distance != 0:
                continue
            owned = key.count(k)
            if owned < 4 and calculate_shanten([*ids, 4 * k + owned]) < distance:
                if distance == 0:
                    waits.add(k)
                if left:
                    width += 1
                    outs += left
        self.shapes[key] = shape = _Shape(distance, outs, width, waits)
        return shape

    def _project(self, action: dict) -> tuple[_Move | None, int]:
        name, target = action["type"], action["tile"]
        if name in ("tsumo", "ron", "ryukyoku"):
            return None, 0
        tiles = self.hand.copy()
        kept = self.bonus
        if name in _CALLS:
            kept += self._bonus(target)
        # Kakan's consumed triple is the old pon already on the table.
        for t in [target] if name == "kakan" else action["consumed"]:
            tiles.remove(t)

        def move(discard=None):
            remaining = tiles.copy()
            own = self.rivers[0]
            bonus, safe = kept, 0
            if discard:
                remaining.remove(discard)
                face = _kind(discard)
                own = own | {face}
                bonus -= self._bonus(discard)
                safe = sum(face in self.rivers[i] for i in self.threats)
            shape = self._shape(remaining)
            return _Move(shape, bool(shape.waits & own), bonus, safe)

        if name == "dahai":
            return move(target), 0
        if name == "none" or name in _KANS:
            return move(), 0
        if name == "reach":
            options = {a["tile"] for a in self.data["actions"] if a["type"] == "dahai"}
        else:
            # Chi and pon have one compulsory discard. Neither end of an
            # adjacent pair is legal, with red fives sharing the same face.
            banned = {_kind(target)}
            a, b = sorted(map(_kind, action["consumed"]))
            if b == a + 1:
                other = a + b - _kind(target)
                if other // 9 == a // 9:
                    banned.add(other)
            options = {t for t in tiles if _kind(t) not in banned}
        moves = [move(t) for t in sorted(options)]
        if name == "reach":
            moves = [m for m in moves if m.shape.distance == 0]
        if not moves:
            raise ValueError("吃碰或立直后没有可用的舍牌")
        best = min(moves, key=lambda m: (m.shape.distance, m.furiten, -m.shape.outs, -m.kept, -m.safe))
        return best, len(moves)

    def actions(self) -> np.ndarray:
        actions = self.data["actions"]
        x = np.zeros((len(actions), ACTION_SIZE), np.float32)
        projections = [self._project(a) for a in actions]
        widest = {}
        for move, _ in projections:
            if move:
                s = move.shape.distance
                widest[s] = max(widest.get(s, 0), move.shape.outs)
        for row, action, (move, count) in zip(x, actions, projections, strict=True):
            name, target, consumed = action["type"], action["tile"], action["consumed"]
            for tile in consumed:
                row[34 + _kind(tile)] += 0.25
            row[68 + ACTION_TYPES.index(name)] = 1
            row[79:82] = name == "dahai" and not action["tsumogiri"], action["tsumogiri"], _red(target)
            row[82:85] = [t in consumed for t in _RED]
            if target:
                k = _kind(target)
                row[k] = 1
                row[85:88] = k >= 27, k < 27 and k % 9 in (0, 8), k in self.value
                row[88:91] = self.dora[k] / 4, self.counts[k] / 4, self.visible[k] / 4
                row[91:94] = [k in river for river in self.rivers[1:]]
                safe = [s in self.threats and k in self.rivers[s] for s in range(1, 4)]
                row[94:97] = safe
                if self.threats:
                    row[97:99] = sum(safe) / len(self.threats), sum(safe) == len(self.threats)
                if name == "chi":
                    row[99 + sum(_kind(t) < k for t in consumed)] = 1
                if action["slot"] is not None:
                    row[102] = (action["slot"] + 1) / 14
                row[103] = (k % 9 + 1) / 9 if k < 27 else 0
                row[105:107] = self.counts[k] >= 2, self.counts[k] >= 3
                if k < 27:
                    for gap in (1, 2):
                        row[106 + gap] = any(
                            n // 9 == k // 9 and self.counts[n] for n in (k - gap, k + gap)
                        )
                row[104] = self.counts[k] == 1 and not row[107:109].any()
                row[110] = k in self.value and (name == "pon" or name in _KANS)
            row[109] = name in _CALLS or name == "kakan"
            row[111] = name in ("ron", "tsumo")
            if move:
                shape = move.shape
                s, best = shape.distance, min(widest)
                row[112:117] = 1, (s + 1) / 9, s == 0, shape.outs / 136, shape.width / 34
                row[117:121] = (
                    _unit(move.kept, 16),
                    move.kept > self.bonus,
                    move.kept < self.bonus,
                    move.furiten,
                )
                row[121:125] = (
                    s == best,
                    s == best and shape.outs == widest[s],
                    (s - best) / 8,
                    (widest[s] - shape.outs) / 136,
                )
                row[125:128] = _unit(move.kept - self.bonus, 5), move.safe / 3, count / 14
        return x


def encode(input: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return one state vector and one row per legal action, in the supplied order."""
    validate_input(input)
    decision = _Decision(input)
    return decision.state(), decision.actions()

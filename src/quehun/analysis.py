"""Computations that use only what the acting player can see."""

from collections import Counter
from dataclasses import dataclass

from riichienv import ActionType as T
from riichienv import calculate_shanten

ORPHANS = frozenset((0, 8, 9, 17, 18, 26, *range(27, 34)))
DRAGONS = (31, 32, 33)
RED = (16, 52, 88)
KINDS = {
    face: index
    for index, face in enumerate(
        [f"{n}{suit}" for suit in "mps" for n in range(1, 10)] + list("ESWNPFC")
    )
}


def visible_counts(obs) -> Counter[int]:
    # RiichiEnv uses physical ids 0..135. A called discard is present in both
    # the river and a meld. It must be counted just once, even for red fives.
    ids = set(obs.hand)
    ids.update(obs.dora_indicators)
    for river in obs.discards:
        ids.update(river)
    for melds in obs.melds:
        for meld in melds:
            ids.update(meld.tiles)
    return Counter(t // 4 for t in ids)


def dora_kind(indicator: int) -> int:
    kind = indicator // 4
    start, count = (kind // 9 * 9, 9) if kind < 27 else (27, 4) if kind < 31 else (31, 3)
    return start + (kind - start + 1) % count


@dataclass(frozen=True)
class Efficiency:
    shanten: int
    ukeire: int
    riichi_count: int
    safe_count: int
    improvements: tuple[tuple[int, int], ...]

    @property
    def risk(self) -> str:
        if not self.riichi_count:
            return "未见立直"
        if self.riichi_count == self.safe_count:
            return "立直家现物" if self.safe_count == 1 else "各立直家现物"
        if not self.safe_count:
            return "非现物"
        return f"对{self.safe_count}/{self.riichi_count}家立直为现物"


def discards(obs, actions) -> dict[int, Efficiency]:
    """Count unseen improvements after each discard, not presumed live wall draws."""
    visible = visible_counts(obs)
    rivers = []
    for p, river in enumerate(obs.discards):
        if p == obs.player_id or not obs.riichi_declared[p]:
            continue
        safe = {t // 4 for t in river}
        # For this riichi only, tiles passed after the declaration are also
        # genbutsu. The declaration discards of later players can be safe too.
        passed = set()
        for event in reversed(obs.events):
            if event["type"] == "reach_accepted" and event["actor"] == p:
                safe.update(passed)
                break
            if event["type"] == "dahai":
                passed.add(KINDS[event["pai"][:2]])
        rivers.append(safe)
    by_kind, by_index = {}, {}
    for i, action in enumerate(actions):
        if action.action_type != T.DISCARD:
            continue
        kind = action.tile // 4
        if kind not in by_kind:
            after = list(obs.hand)
            after.remove(action.tile)
            shanten = calculate_shanten(after)
            own = Counter(t // 4 for t in after)
            improving = tuple(
                (k, 4 - visible[k])
                for k in range(34)
                if own[k] < 4 and calculate_shanten([*after, k * 4]) < shanten
            )
            safe = sum(kind in river for river in rivers)
            by_kind[kind] = Efficiency(
                shanten, sum(n for _, n in improving), len(rivers), safe, improving
            )
        by_index[i] = by_kind[kind]
    return by_index


def yakuman_hint(obs) -> str | None:
    """Only flag close structural routes. No reward bonus or probability claim."""
    melds = obs.melds[obs.player_id]
    own = Counter(t // 4 for t in obs.hand)
    for meld in melds:
        own.update(t // 4 for t in meld.tiles)
    seen = visible_counts(obs)
    if not melds:
        missing = [k for k in ORPHANS if not own[k]]
        if len(missing) <= 2 and all(seen[k] < 4 for k in missing):
            if missing or any(own[k] >= 2 or seen[k] < 4 for k in ORPHANS):
                return f"国士无双 · 已集齐 {13 - len(missing)} 种幺九牌"
    if sum(own[k] >= 3 for k in DRAGONS) >= 2 and all(
        own[k] >= 2 and own[k] + 4 - seen[k] >= 3 for k in DRAGONS
    ):
        return "大三元 · 留意三元牌刻子与剩余张数"
    if not any(m.opened for m in melds):
        triplets = sum(n >= 3 for n in own.values())
        pairs = [k for k, n in own.items() if n == 2]
        if triplets >= 4:
            return "四暗刻 · 留意单骑听牌"
        if triplets == 3 and len(pairs) >= 2 and any(seen[k] < 4 for k in pairs):
            return "四暗刻 · 双碰听牌需自摸完成第四组暗刻"
    return None


def rules_order(obs, actions, metrics: dict[int, Efficiency]) -> list[int]:
    """Deterministic fallback, with conservative calls and an explicit riichi defence rule."""
    dora = [dora_kind(t) for t in obs.dora_indicators]
    least = min((s.shanten for s in metrics.values()), default=9)
    folding = least >= 2 and any(m.safe_count for m in metrics.values())
    value_honors = {*DRAGONS, 27 + obs.round_wind, 27 + (obs.player_id - obs.oya) % 4}

    def key(i):
        a = actions[i]
        if a.action_type in (T.TSUMO, T.RON):
            return (5,)
        if a.action_type == T.RIICHI:
            return (4,)
        if a.action_type == T.DISCARD:
            m = metrics[i]
            kind = a.tile // 4
            bonus = dora.count(kind) + (a.tile in RED)
            return (
                3,
                m.safe_count if folding else 0,
                -m.shanten,
                m.ukeire - 3 * bonus + m.safe_count * 2,
                -bonus,
                kind in ORPHANS and kind not in value_honors,
                a.tile == obs.drawn_tile,
            )
        if a.action_type == T.PON and a.tile // 4 in value_honors:
            return (2,)
        if a.action_type == T.PASS:
            return (1,)
        return (0,)

    return sorted(range(len(actions)), key=key, reverse=True)

"""Four seat rotations of an offline, heterogeneous training table."""

from __future__ import annotations

import hashlib
from itertools import permutations

from riichienv import ActionType as A
from riichienv import calculate_shanten

from ..analysis import DRAGONS, ORPHANS, RED, discards, dora_kind
from ..game import SeatObservation

MIXED = ("mix0", "mix1", "mix2", "mix3")
_ORDERS = tuple(permutations(("rules", "caller", "closed")))


def lineup(policy: str, seed: int) -> tuple[str, str, str, str]:
    """Absolute initial seats, for provenance and sample selection only."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("阵容需要有效的 64 位无符号种子")
    if policy in ("rules", "mortal"):
        return (policy,) * 4
    if policy not in MIXED:
        raise ValueError("未知阵容")
    digest = hashlib.sha256(f"quehun/lineup/v1/{seed}".encode("ascii")).digest()
    others = _ORDERS[int.from_bytes(digest[:8], "big") % len(_ORDERS)]
    base = ("mortal", *others)
    seat = MIXED.index(policy)
    return base[-seat:] + base[:-seat]


def _value_tiles(obs: SeatObservation) -> set[int]:
    return {*DRAGONS, 27 + obs.round_wind, 27 + (obs.player_id - obs.oya) % 4}


def _call(obs, actions, skip):
    """Open for value honors or a path to all simples, checking kuikae first."""
    values = _value_tiles(obs)
    exposed = {t // 4 for meld in obs.melds[obs.player_id] for t in meld.tiles}
    before = calculate_shanten(list(obs.hand))
    choices = []
    for i, action in enumerate(actions):
        if action.action_type not in (A.CHI, A.PON):
            continue
        kind = action.tile // 4
        rest = list(obs.hand)
        for tile in action.consume_tiles:
            rest.remove(tile)
        a, b = sorted(t // 4 for t in action.consume_tiles)
        banned = {kind}
        if a + 1 == b:
            banned.update(k for k in (a - 1, b + 1) if k // 9 == a // 9)
        opened = exposed | {kind, a, b}
        has_value = bool(opened & values)
        for j, discard in enumerate(rest):
            if discard // 4 in banned:
                continue
            after = rest[:j] + rest[j + 1 :]
            if not has_value and (opened & ORPHANS or any(t // 4 in ORPHANS for t in after)):
                continue
            distance = calculate_shanten(after)
            if distance < before or (kind in values and distance == before):
                choices.append((distance, kind not in values, discard in RED, i))
    return min(choices)[-1] if choices else skip


def choose_style(style: str, obs: SeatObservation) -> int:
    """An attacking seat using only its observation, with or without open calls."""
    if style not in ("caller", "closed"):
        raise ValueError("未知训练对手风格")
    actions = obs.legal_actions()
    for i, action in enumerate(actions):
        if action.action_type in (A.TSUMO, A.RON):
            return i
    for i, action in enumerate(actions):
        if action.action_type == A.RIICHI:
            return i
        if action.action_type == A.PASS:
            return _call(obs, actions, i) if style == "caller" else i

    metrics = discards(obs, actions)
    if not metrics:
        raise RuntimeError("训练对手没有合法的舍牌、响应或和牌选择")
    opened = obs.melds[obs.player_id]
    needs_simples = bool(opened) and not any(
        t // 4 in _value_tiles(obs) for meld in opened for t in meld.tiles
    )
    dora = [dora_kind(t) for t in obs.dora_indicators]

    def key(i):
        t, metric = actions[i].tile, metrics[i]
        return (
            needs_simples and t // 4 not in ORPHANS,
            metric.shanten,
            -metric.ukeire,
            dora.count(t // 4) + (t in RED),
            -metric.safe_count,
            t != obs.drawn_tile,
            i,
        )

    return min(metrics, key=key)

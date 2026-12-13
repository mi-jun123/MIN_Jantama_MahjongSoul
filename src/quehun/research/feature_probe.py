"""Synthetic pairs for visible-v1. No recorded games, frequency estimates or training."""

from __future__ import annotations

import numpy as np

from .features import encode


def _east_draw(rivers, calls=(), south_reach=0) -> dict:
    """East draws after complete laps. Each call here takes the preceding seat's discard."""
    hand = "1m 7m 9m 2p 3p 5p 7p 8p 1s 4s 6s 8s E W".split()
    discards = [
        [{"tile": t, "called": False, "riichi": False} for t in river.split()] for river in rivers
    ]
    melds = [[], [], [], []]
    for seat, turn, kind, tiles in calls:
        discards[seat - 1][turn - 1]["called"] = True
        melds[seat].append({"type": kind, "tiles": tiles.split()})
    if south_reach:
        discards[1][south_reach - 1]["riichi"] = True
    stake = int(bool(south_reach))
    reached = [False, bool(south_reach), False, False]
    return {
        "seat": 0,
        "seat_wind": "E",
        "round_wind": "E",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": stake,
        "remaining": 70 - sum(map(len, discards)) + len(calls) - 1,
        "scores": [25000, 25000 - 1000 * stake, 25000, 25000],
        "indicators": ["6p"],
        "rivers": discards,
        "melds": melds,
        "riichi": reached,
        "riichi_accepted": reached.copy(),
        "declaring": False,
        "last_discard": None,
        "hand": hand,
        "drawn": hand[-1],
        "actions": [
            {"type": "dahai", "tile": t, "slot": i, "consumed": [], "tsumogiri": i == 13}
            for i, t in enumerate(hand)
        ],
    }


def examples() -> dict[str, tuple[dict, dict]]:
    """Change one public distinction per pair, with identical legal discards."""
    timing = ("9m 1p", "S F", "7p 9s", "N C")
    red = ("5m", "4m", "N", "P")
    groups = ("2m 3m 4m", "N C P", "8p 1s 7s", "9s 6p 1m")
    pons = [(1, i, "pon", f"{t} {t} {t}") for i, t in enumerate(groups[0].split(), 1)]
    return {
        "riichi_timing": (_east_draw(timing, south_reach=1), _east_draw(timing, south_reach=2)),
        "red_ownership": (
            _east_draw(red, [(1, 1, "pon", "5m 5m 5mr"), (2, 1, "chi", "4m 5m 6m")]),
            _east_draw(red, [(1, 1, "pon", "5m 5m 5m"), (2, 1, "chi", "4m 5mr 6m")]),
        ),
        # Both sequences consume the same 223344m from South's hand.
        "meld_groups": (
            _east_draw(groups, [(1, i, "chi", "2m 3m 4m") for i in (1, 2, 3)]),
            _east_draw(groups, pons),
        ),
    }


def public_context(state: dict) -> dict:
    """Per-river declaration position (one-based, zero if absent), not a global timeline."""
    return {
        "riichi_position": [
            next((i for i, d in enumerate(river, 1) if d["riichi"]), 0) for river in state["rivers"]
        ],
        "red_in_melds": [
            sum(t.endswith("r") for group in groups for t in group["tiles"]) for groups in state["melds"]
        ],
        "meld_types": [[group["type"] for group in groups] for groups in state["melds"]],
    }


def probe_collisions() -> dict:
    """Compare all encoded values, retaining only the minimal public witnesses."""
    results = {}
    for name, (a, b) in examples().items():
        state_a, actions_a = encode(a)
        state_b, actions_b = encode(b)
        context_a, context_b = public_context(a), public_context(b)
        results[name] = {
            "state_equal": np.array_equal(state_a, state_b),
            "actions_equal": np.array_equal(actions_a, actions_b),
            "legal_actions": len(actions_a),
            "context_equal": context_a == context_b,
            "context_a": context_a,
            "context_b": context_b,
        }
    return results

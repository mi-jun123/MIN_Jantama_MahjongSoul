"""Public witnesses for three exact visible-v1 collisions in synthetic decisions."""

from collections import Counter

import pytest

from quehun.research.dataset import validate_input

pytest.importorskip("numpy")
probe = pytest.importorskip("quehun.research.feature_probe")


def test_synthetic_draws_have_consistent_seats_calls_and_discard_slots():
    remaining = {"riichi_timing": 61, "red_ownership": 67, "meld_groups": 60}
    for name, (a, b) in probe.examples().items():
        assert a["actions"] == b["actions"]
        for state in (a, b):
            validate_input(state)
            assert state["seat"] == 0 and state["drawn"] == "W"
            assert state["remaining"] == remaining[name]
            assert [action["slot"] for action in state["actions"]] == list(range(14))
            for seat, groups in enumerate(state["melds"]):
                called = [d["tile"] for d in state["rivers"][seat - 1] if d["called"]]
                for tile, group in zip(called, groups, strict=True):
                    assert tile in group["tiles"]
            if name == "meld_groups":
                tiles = Counter(t for group in state["melds"][1] for t in group["tiles"])
                tiles.subtract(d["tile"] for d in state["rivers"][0])
                assert tiles == Counter("2m 2m 3m 3m 4m 4m".split())


def test_each_v1_collision_has_one_distinguishing_public_signal():
    expected = {
        "riichi_timing": ("riichi_position", [0, 1, 0, 0], [0, 2, 0, 0]),
        "red_ownership": ("red_in_melds", [0, 1, 0, 0], [0, 0, 1, 0]),
        "meld_groups": ("meld_types", [[], ["chi"] * 3, [], []], [[], ["pon"] * 3, [], []]),
    }
    results = probe.probe_collisions()
    assert results.keys() == expected.keys()
    for name, (key, before, after) in expected.items():
        row = results[name]
        assert row["state_equal"] and row["actions_equal"] and row["legal_actions"] == 14
        assert not row["context_equal"]
        assert row["context_a"][key] == before
        assert row["context_b"] == {**row["context_a"], key: after}

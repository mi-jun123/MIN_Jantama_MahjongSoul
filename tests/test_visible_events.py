"""Regression tests for the local event-source feasibility check."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_events import VisibleHand, benchmark  # noqa: E402


def opening():
    return {
        "type": "start_kyoku",
        "tehais": [
            ["?"] * 13,
            "1m 1m 2m 3m 5mr 5m 6m 1p 2p 3p 1s 2s 3s".split(),
            ["?"] * 13,
            ["?"] * 13,
        ],
    }


def test_visible_events_roundtrip_and_other_draws_do_not_change_self():
    seat = VisibleHand(1)
    events = [
        opening(),
        {"type": "tsumo", "actor": 0, "pai": "?"},
        {"type": "tsumo", "actor": 1, "pai": "5m"},
    ]
    for event in events:
        seat.update(event)
    assert seat.hand == opening()["tehais"][1] + ["5m"]
    assert seat.drawn == "5m"
    seat.update({"type": "dahai", "actor": 1, "pai": "5mr"})
    assert seat.drawn is None and "5mr" not in seat.hand
    seat.update({"type": "pon", "actor": 1, "consumed": ["1m", "1m"]})
    seat.update({"type": "dahai", "actor": 1, "pai": "2m"})
    seat.update({"type": "tsumo", "actor": 1, "pai": "1m"})
    seat.update({"type": "kakan", "actor": 1, "pai": "1m", "consumed": ["1m"] * 3})
    assert len(seat.hand) == 10 and seat.drawn is None
    seat.update({"type": "tsumo", "actor": 1, "pai": "S"})
    assert seat.drawn == "S"
    seat.update({"type": "end_kyoku"})
    assert not seat.ready and not seat.hand and seat.drawn is None


def test_duplicate_missing_or_unknown_self_event_requires_new_baseline():
    seat = VisibleHand(1)
    draw = {"type": "tsumo", "actor": 1, "pai": "5pr"}
    with pytest.raises(ValueError):
        seat.update(draw)
    seat.update(opening())
    seat.update(draw)
    with pytest.raises(ValueError):
        seat.update(draw)
    assert not seat.ready
    with pytest.raises(ValueError):
        seat.update({"type": "dahai", "actor": 1, "pai": "1p"})
    seat.update(opening())
    with pytest.raises(ValueError):
        seat.update({**draw, "pai": "?"})
    assert not seat.ready
    seat.update(opening())
    assert seat.ready and len(seat.hand) == 13


def test_resync_returns_the_last_draw_only_and_can_continue():
    history = [
        opening(),
        {"type": "tsumo", "actor": 1, "pai": "5pr"},
        {"type": "dahai", "actor": 1, "pai": "5m"},
        {"type": "tsumo", "actor": 2, "pai": "?"},
    ]
    waiting = VisibleHand.from_round(1, history)
    assert waiting.ready and waiting.drawn is None
    history.append({"type": "tsumo", "actor": 1, "pai": "1m"})
    restored = VisibleHand.from_round(1, history)
    assert restored.drawn == "1m" and restored.hand.count("1m") == 3
    assert "5pr" in restored.hand and "5mr" in restored.hand and "5m" not in restored.hand
    waiting.update(history[-1])
    assert waiting == restored
    restored.update({"type": "dahai", "actor": 1, "pai": "1m"})
    assert restored.drawn is None and restored.hand.count("1m") == 2
    assert len(history[0]["tehais"][1]) == 13


@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"type": "tsumo", "actor": 1, "pai": "2m"}],
        [opening(), opening()],
        [opening(), {"type": "end_kyoku"}],
        [opening(), {"type": "hora", "actor": 0}],
        [opening(), {"type": "tsumo", "actor": 1}],
        [opening(), {"type": "chi", "actor": 1}],
        [
            opening(),
            {"type": "tsumo", "actor": 1, "pai": "E"},
            {"type": "dahai", "actor": 1, "pai": "F"},
        ],
    ],
)
def test_resync_rejects_invalid_prefix_without_publishing_partial_state(history):
    with pytest.raises(ValueError):
        VisibleHand.from_round(1, history)


def test_resync_rejects_missing_or_hidden_seat():
    for seat in (-1, 0, 2, 3, 4):
        with pytest.raises(ValueError):
            VisibleHand.from_round(seat, [opening()])


def test_local_four_seats_incremental_events_match_rule_engine():
    # This seed exercises both forced decisions and multi-action windows.
    report = benchmark(2, 2)
    assert report["windows_checked"] > 100
    assert report["resync_checks"] == report["windows_checked"]
    assert 0 < report["multi_action_windows"] < report["windows_checked"]
    for action in ("tsumo", "dahai", "pon", "chi"):
        assert report["self_events"][action] > 0

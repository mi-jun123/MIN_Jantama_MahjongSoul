"""Ordinary ron routes on visible open hands, independent of the model."""

import pytest

from quehun.context import TableContext
from quehun.hand import analyze_hand

OPEN = "2m 3m 4m 2p 2p 3p 4p 5p 6s 8s 9s".split()
MELD = "4s 5s 6s".split()
THREE = "2m 3m 4m 3p 4p 5p 4s 5s 6s".split()


def test_keeping_dora_cannot_replace_tanyao_when_both_discards_wait_on_seven():
    context = TableContext(melds=MELD, indicators=["8s"])
    first, second, third = analyze_hand(OPEN, context=context)["candidates"]
    assert first["improvements"] == second["improvements"] == [{"tile": "7s", "count": 4}]
    assert (first["tile"], first["ron_priority"]) == ("9s", 2)
    assert (second["tile"], second["ron_priority"]) == ("6s", 0)
    assert "普通荣和有役" in first["reason"] and "宝牌" in first["reason"]
    assert "普通荣和无役" in second["reason"]
    assert "ron_priority" not in third


@pytest.mark.parametrize("sets", [1, 2, 3])
def test_priority_is_available_for_the_first_call_and_for_further_calls(sets):
    known = THREE[: 3 * (sets - 1)]
    current = "6m 8m 9m 2s 2s".split() + THREE[3 * (sets - 1) : 6]
    context = TableContext(melds=[*MELD, *known], indicators=["8m"])
    previous = [*current, "4s", "5s"]
    result = analyze_hand(current, previous=previous, context=context)
    assert result["call_limits"] == ["3s", "6s"]
    assert result["candidates"][0]["tile"] == "9m"
    assert result["candidates"][0]["ron_priority"] == 2


@pytest.mark.parametrize(
    ("winds", "priority"),
    [
        ({}, 1),
        ({"round_wind": "E"}, 1),
        ({"seat_wind": "S"}, 1),
        ({"seat_wind": "N"}, 2),
        ({"round_wind": "N"}, 2),
        ({"seat_wind": "S", "round_wind": "E"}, 0),
    ],
)
def test_only_wind_independent_verdicts_are_definitive(winds, priority):
    context = TableContext(melds=["N"] * 3, **winds)
    best = analyze_hand(OPEN, context=context)["candidates"][0]
    assert best["ron_priority"] == priority
    if priority == 1:
        assert (
            "待核对" in best["reason"] and "无役" not in best["reason"] and "有役" not in best["reason"]
        )


def test_discard_furiten_demotes_a_wider_wait_even_when_the_old_face_is_exhausted():
    hand = "3m 4m 6m 4p 4p".split()
    melds = "2m 3m 4m 2p 3p 4p 3s 4s 5s".split()
    for other in ([], ["2m", "2m"]):
        context = TableContext(melds=melds, rivers=[["2m"], other, [], []])
        first, second, _ = analyze_hand(hand, context=context)["candidates"]
        assert first["tile"] == "3m" and first["ron_priority"] == 2
        assert second["tile"] == "6m" and second["ron_priority"] == 0
        assert "振听" in second["reason"] and second["ukeire"] >= first["ukeire"]


def test_one_sided_yaku_never_grants_the_other_wait_or_the_last_discard_bonus():
    hand = "2s 3s 7s 7s N".split()
    context = TableContext(melds=THREE, remaining=0)
    result = analyze_hand(hand, context=context)
    best = result["candidates"][0]
    assert best["ron_priority"] == 2 and "仅确认四索有役" in best["reason"]
    assert best["ukeire"] == 7  # Shape count still includes the terminal wait.
    context.rivers[1] = ["4s"] * 3
    best = analyze_hand(hand, context=context)["candidates"][0]
    assert best["ron_priority"] == 0 and "普通荣和无役" in best["reason"]


def test_ambiguous_flat_groups_cannot_guarantee_all_triplets():
    context = TableContext(melds="1m 1m 1m 2m 2m 2m 3m 3m 3m 9p 9p 9p".split())
    choices = analyze_hand(["7s", "E"], context=context)["candidates"]
    # The 7s pair gives toitoi only if the first three sets are all pon.
    assert next(c for c in choices if c["tile"] == "E")["ron_priority"] == 1


def test_red_five_and_known_quad_are_not_counted_as_a_yaku():
    context = TableContext(melds="4s 5sr 6s 2m 2m 2m 2m 3p 4p 5p".split())
    choices = analyze_hand("6m 8m 9m 2s 2s".split(), context=context)["candidates"]
    assert [(c["tile"], c["ron_priority"]) for c in choices[:2]] == [("9m", 2), ("6m", 0)]


@pytest.mark.parametrize(
    "context",
    [
        TableContext(),
        TableContext(melds=MELD, riichi=[False, False, True, False]),
        TableContext(melds=MELD, indicators=["5sr", "5sr"]),
    ],
)
def test_threat_or_incomplete_or_conflicting_table_preserves_existing_ranker(context):
    result = analyze_hand(OPEN, context=context)
    assert all("ron_priority" not in c for c in result["candidates"])
    short = analyze_hand("6m 8m 9m 2s 2s".split(), context=TableContext(melds=MELD))
    assert all("ron_priority" not in c for c in short["candidates"])

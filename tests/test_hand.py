import json
from collections import Counter
from random import Random

import pytest
from riichienv import calculate_shanten

from quehun.game import tile
from quehun.hand import analyze_hand


@pytest.mark.parametrize(
    "hand",
    [
        "1m 2m 3m 4p 5pr 6p 7s 8s 9s E E E P P",
        "1m 1m 9m 1p 9p 1s 9s E S W N P F C",
        "1m 1m 2s 2s 3p 3p 5mr 5m E E S S N N",
        "1m 2m 3m 4p 5p 6p 7s 8s 9s E E",
        "1m 1m 1m 4p 5p 6p P P",
        "P P P E E",
        "5m 5mr",
    ],
)
def test_stop_on_completed_shape_without_claiming_yaku(hand):
    result = analyze_hand(hand.split())
    assert result["status"] == "complete"
    assert result["candidates"] == []
    assert "役种" in result["note"]


def test_unsorted_screen_slots_and_two_sided_wait_with_visible_tiles():
    hand = "1m 2m 3m C 5pr 6p 7s 8s 9s E E 2s 3s 4p".split()
    visible = ["1s"] * 4 + ["4s"]
    result = analyze_hand(hand, visible=visible)
    first = result["candidates"][0]
    assert result["status"] == "ready"
    assert (first["index"], first["tile"], first["shanten"], first["ukeire"]) == (3, "C", 0, 3)
    assert first["improvements"] == [{"tile": "4s", "count": 3}]
    assert "未见" in result["note"]
    assert "未评估放铳" in result["note"]


def test_closed_special_routes():
    first = analyze_hand("1m 9m 1p 9p 1s 9s E S W N P F C 5p".split())["candidates"][0]
    assert (first["tile"], first["shanten"], first["ukeire"]) == ("5p", 0, 39)
    assert len(first["improvements"]) == 13
    pairs = "1m 1m 1s 1s 1p 1p E E W W P P C 5p".split()
    first = analyze_hand(pairs, visible=["C", "C"])["candidates"][0]
    assert (first["tile"], first["shanten"], first["ukeire"]) == ("C", 0, 3)
    assert first["improvements"] == [{"tile": "5p", "count": 3}]


def test_open_shapes_combine_red_and_plain_draws_and_exclude_dead_tiles():
    hand = "3m 4m W W 7m".split()
    result = analyze_hand(hand)
    assert "3 组固定面子" in result["note"]
    assert result["candidates"][0]["improvements"] == [
        {"tile": "2m", "count": 4},
        {"tile": "5m", "count": 4},
    ]
    visible = ["2m"] * 4 + ["5mr"]
    first = analyze_hand(hand, visible=visible)["candidates"][0]
    assert first["improvements"] == [{"tile": "5m", "count": 3}]
    no_outs = analyze_hand(hand, visible=[*visible, "5m", "5m", "5m"])
    assert no_outs["candidates"][0]["ukeire"] > 0
    assert no_outs["candidates"][0]["tile"] != "7m"


def test_rightmost_identical_slot_and_red_five_is_distinct():
    hand = "5m 5mr 5m C 5m".split()
    candidates = analyze_hand(hand)["candidates"]
    assert [(c["tile"], c["index"]) for c in candidates] == [("5m", 4), ("5mr", 1), ("C", 3)]
    assert candidates[0]["improvements"] == candidates[1]["improvements"] == [{"tile": "C", "count": 3}]
    assert "宝牌" in candidates[1]["reason"]
    assert "宝牌" not in candidates[0]["reason"]


def test_actual_dora_and_genbutsu_are_labels_not_extra_seen_copies():
    assert analyze_hand(["1m", "5m"])["candidates"][0]["tile"] == "1m"
    first = analyze_hand(["1m", "5m"], dora=["1m"])["candidates"][0]
    assert first["tile"] == "5m"
    assert first["improvements"] == [{"tile": "1m", "count": 3}]
    first = analyze_hand(["5mr", "E"], safe=["5m"])["candidates"][0]
    assert first["tile"] == "5mr"
    assert "现物" in first["reason"]
    first = analyze_hand(["5m", "E"], dora=["5mr", "5m"], visible=["5m", "5m", "5mr"])
    assert first["candidates"][0]["tile"] == "5m"  # the other discard has no unseen waits
    assert first["candidates"][1]["ukeire"] == 0
    assert "均已见到" in first["candidates"][1]["reason"]


def test_genbutsu_defence_for_distant_hand_only():
    hand = "1m 3m 5p 9s F P N S".split()
    assert analyze_hand(hand)["candidates"][0]["tile"] != "1m"
    result = analyze_hand(hand, safe=["1m"])
    assert result["candidates"][0]["tile"] == "1m"
    assert "优先打现物" in result["note"]
    assert "仅针对" in result["note"]
    ready = analyze_hand("3m 4m W W 7m".split(), safe=["W"])
    assert ready["candidates"][0]["tile"] == "7m"
    assert "优先打现物" not in ready["note"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hand": None},
        {"hand": "EE"},
        {"hand": []},
        {"hand": ["1m"] * 13},
        {"hand": ["5m", "0s"]},
        {"hand": ["E", None]},
        {"hand": ["5pr", "5pr"]},
        {"hand": ["5m"] * 4 + ["S"]},
        {"hand": ["1p", "S"], "visible": ["1p"] * 4},
        {"hand": ["5sr", "S"], "visible": ["5sr"]},
        {"hand": ["5s", "5s"], "visible": ["5s", "5s"]},
        {"hand": ["E", "E"], "safe": ["白"]},
        {"hand": ["E", "N"], "dora": [["C"]]},
        {"hand": ["E", "N"], "visible": ""},
    ],
)
def test_invalid_counts_codes_and_types_rejected_even_for_complete_shapes(kwargs):
    with pytest.raises(ValueError, match="[一-龥]"):
        analyze_hand(**kwargs)


def test_unseen_counts_match_exact_unseen_physical_copies_and_do_not_mutate_input():
    rng = Random(7831)
    for size in (14, 11, 8, 5, 2):
        for _ in range(5):
            deck = rng.sample(range(136), 136)
            hand = [tile(i) for i in deck[:size]]
            visible = [tile(i) for i in deck[size:70]]
            result = analyze_hand(hand, visible=visible)
            assert result == json.loads(json.dumps(analyze_hand(hand, visible=visible)))
            assert hand + visible == [tile(i) for i in deck[:70]]
            assert len(result["candidates"]) == (
                0 if calculate_shanten(deck[:size]) == -1 else min(3, len(set(hand)))
            )
            for candidate in result["candidates"]:
                after = deck[:size]
                assert tile(after.pop(candidate["index"])) == candidate["tile"]
                shanten = calculate_shanten(after)
                assert candidate["shanten"] == shanten
                draws = Counter(
                    tile(i)[:2] for i in deck[70:] if calculate_shanten([*after, i]) < shanten
                )
                assert candidate["ukeire"] == draws.total()
                assert {item["tile"]: item["count"] for item in candidate["improvements"]} == draws

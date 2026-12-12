"""Precomputed choices must match single-offer checks without storing hand state."""

import json
from collections import Counter
from itertools import combinations
from random import Random

import pytest

from quehun.call_plan import plan_calls
from quehun.calls import advise_call
from quehun.context import TableContext
from quehun.game import tile

RED = "2m 3m 4m 2p 3p 4p 6s 7s 4s 4s 5mr 5m 9m".split()
DENSE = "2m 3m 4m 5m 5m 6m 7m 2p 3p 4p 5p 6p 7p".split()
OPEN = "1m 4m 1p 6s 8p 8s 7s 3p 4p 5p".split()


def _lookup(plan):
    rows = {(r["offered"], r["kind"]): r for r in plan["options"]}
    assert len(rows) == len(plan["options"])
    return rows


def test_same_tile_different_buttons_are_independent_and_pon_is_seat_agnostic():
    plan = plan_calls(RED)
    assert plan["status"] == "ready"
    rows = _lookup(plan)
    assert ("5mr", "chi") not in rows and ("5mr", "pon") not in rows
    chi = rows["5m", "chi"]
    assert (chi["action"], chi["seat"], chi["consumed"], chi["discard"]) == ("pass", 3, [], None)
    pon = rows["5m", "pon"]
    assert (pon["action"], pon["seat"], pon["consumed"], pon["discard"]) == (
        "pon",
        1,
        ["5mr", "5m"],
        "9m",
    )
    for seat in (1, 2, 3):
        direct = advise_call(RED, "5m", seat, available={"pon"})
        assert all(pon[k] == direct[k] for k in direct if k != "seat")


def test_all_chi_pairs_including_alternate_red_copies_are_retained_once():
    hand = DENSE.copy()
    hand[4] = "5mr"
    option = _lookup(plan_calls(hand))["4m", "chi"]
    assert option["combinations"] == [
        ["2m", "3m"],
        ["3m", "5m"],
        ["3m", "5mr"],
        ["5m", "6m"],
        ["5mr", "6m"],
    ]
    ordinary = _lookup(plan_calls(DENSE))["4m", "chi"]
    assert ordinary["combinations"] == [["2m", "3m"], ["3m", "5m"], ["5m", "6m"]]


@pytest.mark.parametrize(
    ("indicator", "river", "remaining"),
    [([], [], {"5m", "5mr"}), (["5m"], [], {"5mr"}), ([], ["5mr"], {"5m"}), (["5m"], ["5mr"], set())],
)
def test_exhausted_ordinary_or_red_offers_never_enter_plan(indicator, river, remaining):
    table = TableContext(indicators=indicator, rivers=[[], [], river, []])
    rows = _lookup(plan_calls(DENSE, table))
    assert {(t, kind) for t, kind in rows if t[:2] == "5m"} == {
        (t, kind) for t in remaining for kind in ("chi", "pon")
    }
    for t in remaining:
        for kind in ("chi", "pon"):
            assert rows[t, kind]["action"] == "check"
            assert "荣和" in rows[t, kind]["reason"]


def test_complete_prior_melds_keep_kuikae_and_incomplete_or_invalid_reads_do_not_advise():
    table = TableContext(melds=["C"] * 3)
    item = _lookup(plan_calls(OPEN, table))["6p", "chi"]
    assert item["consumed"] == ["4p", "5p"] and item["discard"] == "1m"
    assert "3p" in OPEN and item["discard"] != "3p"
    partial = plan_calls(OPEN)
    assert partial["status"] == "check"
    assert _lookup(partial)["6p", "chi"]["action"] == "check"
    for invalid in (
        TableContext(melds=["C", "C", "E"]),
        TableContext(indicators=["?"]),
        TableContext(rivers=[[], ["1m"] * 4, [], []]),
    ):
        assert plan_calls(OPEN, invalid) == {"status": "check", "options": []}
    short = plan_calls(
        ["C", "C", "E", "N"], TableContext(melds="2m 3m 4m 1p 1p 1p 5sr 5s 5s 5s".split())
    )
    assert _lookup(short)["C", "pon"]["action"] == "pon"


def test_locked_unavailable_invalid_and_stateless_results():
    assert plan_calls(RED, TableContext(riichi=[True, False, False, False])) == {
        "status": "locked",
        "options": [],
    }
    for hand in (["P"], "1m 4m 7m 1p 4p 7p 1s 4s 7s E S W N".split()):
        assert plan_calls(hand) == {"status": "unavailable", "options": []}
    for invalid in (RED[:-1], ["5mr", "5mr", "3s", "C"]):
        with pytest.raises(ValueError):
            plan_calls(invalid)
    hand = RED.copy()
    table = TableContext(indicators=["4m"])
    a = plan_calls(hand, table)
    expected = json.loads(json.dumps(a))
    a["options"][0]["combinations"][0].clear()
    assert plan_calls(hand, table) == expected
    assert hand == RED and table == TableContext(indicators=["4m"])


def test_independently_enumerated_pairs_match_complete_plans():
    # Use a physical shuffle and a separate sequence/pon test. Never supply
    # the unseen pool to the planner.
    rng = Random(20261213)
    for _ in range(12):
        deck = [tile(i) for i in rng.sample(range(136), 136)]
        hand = deck[:13]
        table = TableContext(indicators=[deck[13]], rivers=[deck[14:24], deck[24:34], [], []])
        rows = _lookup(plan_calls(hand, table))
        expected = set()
        for offered in set(deck[34:]):
            for a, b in combinations(hand, 2):
                names = [n[:2] for n in (a, b, offered)]
                if len(set(names)) == 1:
                    kind = "pon"
                elif all(len(n) == 2 and n[1:] == names[2][1:] for n in names):
                    low, mid, high = sorted(int(n[0]) for n in names)
                    if not low + 1 == mid == high - 1:
                        continue
                    kind = "chi"
                else:
                    continue
                expected.add((offered, kind, tuple(sorted((a, b)))))
        actual = Counter(
            (offered, kind, tuple(sorted(pair)))
            for (offered, kind), row in rows.items()
            for pair in row["combinations"]
        )
        assert actual == Counter(expected)

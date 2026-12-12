"""Visible table context, genbutsu and immediate-call interactions."""

from collections import Counter

import pytest
from fastapi.testclient import TestClient

from quehun import server
from quehun.analysis import KINDS
from quehun.context import TableContext
from quehun.hand import analyze_hand

FAR = "1m 3m 4m 7m 9m 1p 3p 4p 9p 5sr 8s 9s P E".split()
NEAR = "1m 2m 3m 2p 3p 4p 3s 4s E E 9m".split()


@pytest.mark.parametrize(
    ("indicator", "dora"),
    [
        ("9m", "1m"),
        ("4s", "5s"),
        ("5pr", "6p"),
        ("N", "E"),
        ("W", "N"),
        ("P", "F"),
        ("F", "C"),
        ("C", "P"),
    ],
)
def test_dora_cycles(indicator, dora):
    assert TableContext(indicators=[indicator]).bonuses == Counter({KINDS[dora]: 1})


def test_indicator_is_visible_but_dora_is_a_label_and_stacks_only_on_duplicate_indicators():
    first = analyze_hand(["1m", "5m"], context=TableContext(indicators=["9m"]))
    assert first["candidates"][0]["tile"] == "5m"
    assert first["candidates"][0]["improvements"] == [{"tile": "1m", "count": 3}]
    context = TableContext(indicators=["9m", "9m", "4s"])
    assert "一万×2" in context.bonus_note
    assert context.bonuses[KINDS["1m"]] == 2
    dual = analyze_hand(["1m", "5m"], dora=["1m", "5m"], context=TableContext(indicators=["9m"]))
    assert dual["candidates"][0]["tile"] == "1m"
    limited = analyze_hand(NEAR, context=TableContext(indicators=["2s"]))
    assert limited["candidates"][0]["improvements"] == [
        {"tile": "2s", "count": 3},
        {"tile": "5s", "count": 4},
    ]


def test_only_riichi_players_own_rivers_inform_defence_and_red_fives_share_genbutsu():
    table = TableContext(
        rivers=[["P"], ["1m", "9p"], ["1m"], ["E"]],
        riichi=[False, True, True, False],
    )
    assert analyze_hand(FAR)["candidates"][0]["tile"] == "E"
    result = analyze_hand(FAR, context=table)
    assert result["context_used"] and "优先打现物" in result["note"]
    first, second, third = result["candidates"]
    assert first["tile"] == "1m" and "2 家立直均为现物" in first["safety"]
    assert first["safe_seats"] == [1, 2]
    assert second["tile"] == "9p" and second["safety"] == "仅对下家为现物（1/2）"
    assert second["safe_seats"] == [1]
    assert "未确认" in third["safety"] and third["safe_seats"] == []
    assert all("绝对" not in c["reason"] for c in result["candidates"])
    single = TableContext(rivers=[[], [], ["5s"], []], riichi=[False, False, True, False])
    first = analyze_hand(FAR, context=single)["candidates"][0]
    assert first["tile"] == "5sr" and first["safety"] == "立直家现物"
    assert first["safe_seats"] == [2]
    assert "宝牌" in first["reason"]


@pytest.mark.parametrize(
    ("riichi", "covered", "label"),
    [
        ([1, 3], [3], "仅对上家为现物（1/2）"),
        ([2, 3], [2], "仅对对家为现物（1/2）"),
        ([1, 2, 3], [1, 3], "仅对下家、上家为现物（2/3）"),
        ([1, 2, 3], [2, 3], "仅对对家、上家为现物（2/3）"),
        ([1, 2, 3], [1, 2, 3], "对 3 家立直均为现物"),
    ],
)
def test_multi_riichi_names_use_real_seats_in_table_order(riichi, covered, label):
    table = TableContext(
        rivers=[["1m"] if seat in covered else [] for seat in range(4)],
        riichi=[seat in riichi for seat in range(4)],
    )
    first = analyze_hand(FAR, context=table)["candidates"][0]
    assert first["tile"] == "1m" and first["safe_seats"] == covered
    assert first["safety"] == label and label in first["reason"]


def test_manual_genbutsu_does_not_invent_a_seat():
    first = analyze_hand(FAR, safe=["1m"])["candidates"][0]
    assert first["tile"] == "1m" and first["safety"] == "已标记为现物"
    assert first["safe_seats"] == []


def test_conflicting_red_five_does_not_restore_unattributed_genbutsu():
    # FAR already holds the sole red 5s. Dropping the conflicting context
    # must not make a seatless mark look safe against its riichi player.
    table = TableContext(indicators=["5sr"], riichi=[False, True, False, False])
    result = analyze_hand(FAR, safe=["1m"], context=table)
    assert not result["context_used"] and "冲突" in result["note"]
    assert "优先打现物" not in result["note"]
    assert result["candidates"] == analyze_hand(FAR)["candidates"]


def test_near_tenpai_preserves_efficiency_and_warns_about_riichi_and_exhausted_furiten_wait():
    context = TableContext(
        rivers=[["5sr"], ["3s", "5s"], ["5s", "5s"], []],
        riichi=[False, True, False, False],
    )
    result = analyze_hand(NEAR, context=context)
    best = result["candidates"][0]
    assert best["tile"] == "9m" and best["shanten"] == 0
    assert best["improvements"] == [{"tile": "2s", "count": 4}]
    assert "振听" in best["reason"] and "未确认" in best["safety"]
    assert "优先打现物" not in result["note"]


@pytest.mark.parametrize(
    ("spent", "meld", "ukeire"),
    [
        ("3s 4s", "2s 3s 4s", 7),
        ("2s 2s", "2s 2s 2s", 5),
        ("1s 3s", "1s 2s 3s", 7),
        ("4s 6s", "4s 5sr 6s", 7),
    ],
)
def test_inferred_and_observed_call_is_counted_once(spent, meld, ukeire):
    previous = [*NEAR, *spent.split()]
    context = TableContext(melds=meld.split())
    result = analyze_hand(NEAR, previous=previous, context=context)
    assert result["context_used"]
    best = result["candidates"][0]
    assert best["tile"] == "9m" and best["ukeire"] == ukeire
    assert (
        best["improvements"] == analyze_hand(NEAR, visible=meld.split())["candidates"][0]["improvements"]
    )
    inferred_only = analyze_hand(NEAR, previous=previous, context=TableContext(indicators=["7m"]))
    assert inferred_only["candidates"][0]["ukeire"] == (8 if len(result["call_limits"]) == 2 else ukeire)


def test_old_meld_without_current_call_and_kan_copies_are_counted():
    current = "2p 3p 4p 3s 4s E E 9m".split()
    context = TableContext(melds=["5s", "5sr", "5s", "5s"])
    result = analyze_hand(current, previous=[*current, "1s", "3s"], context=context)
    assert result["context_used"]
    assert result["candidates"][0]["improvements"] == [{"tile": "2s", "count": 3}]


@pytest.mark.parametrize(
    ("latest", "indicator", "valid"),
    [
        ("3s 4s 5sr", "5mr", True),  # Three distinct red fives across the melds and indicator.
        ("3s 4s 5sr", "5sr", False),  # Duplicate red five.
        ("3s 4s 6s", "5mr", False),  # Broken run.
        ("7m 8m 9m", "5mr", False),  # Legal run, incompatible with the consumed tiles.
    ],
)
def test_complete_meld_reading_with_old_kan_and_two_sided_chi(latest, indicator, valid):
    current = "2p 3p 4p 3s 4s E E 9m".split()
    table = TableContext(indicators=[indicator], melds=["5p", "5pr", "5p", "5p", *latest.split()])
    result = analyze_hand(current, previous=[*current, "3s", "4s"], context=table)
    assert result["context_used"] is valid
    assert result["call_limits"] == ["2s", "5s"]
    assert result["candidates"][0]["improvements"] == [
        {"tile": "2s", "count": 4},
        {"tile": "5s", "count": 3 if valid else 4},
    ]


@pytest.mark.parametrize(
    "table",
    [
        TableContext(indicators=["UNKNOWN"]),
        TableContext(melds=["E", "P", "C"]),
        TableContext(melds=["C"] * 3),
        TableContext(rivers=[["1m"] * 4, [], [], []]),
        TableContext(rivers=[[], ["F"] * 3, [], []], riichi=[False, True, False, False]),
    ],
)
def test_conflict_disables_table_data_but_preserves_kuikae(table):
    current = "1m 3m 6m 8m 9m 3p 6p 6s 8s F F".split()
    previous = [*current, "4p", "5p"]
    baseline = analyze_hand(current, previous=previous)
    result = analyze_hand(current, previous=previous, context=table)
    assert not result["context_used"]
    assert result["call_limits"] == ["3p", "6p"]
    assert result["candidates"] == baseline["candidates"]
    assert all(c["safe_seats"] == [] for c in result["candidates"])
    assert "冲突" in result["note"]


def test_self_riichi_suppresses_free_discards_even_on_context_conflict():
    for indicators in ([], ["?"]):
        context = TableContext(riichi=[True, False, False, False], indicators=indicators)
        result = analyze_hand(FAR, context=context)
        assert result["status"] == "checking" and not result["candidates"]
        assert "本人已立直" in result["note"]
        complete = analyze_hand("1m 2m 3m 4p 5p 6p 7s 8s 9s E E E P P".split(), context=context)
        assert complete["status"] == "complete"


def test_stateless_api_seat_count_types_and_optional_fields():
    with TestClient(server.create_app(), base_url="http://127.0.0.1") as client:

        def send(context):
            return client.post("/api/live/hand", json={"hand": FAR, "context": context})

        response = send(
            {"indicators": ["4s"], "rivers": [[], ["1m"], [], []], "riichi": [False, True, False, False]}
        )
        assert response.status_code == 200
        assert response.json()["context_used"]
        assert "宝牌五索" in response.json()["note"]
        assert response.json()["candidates"][0]["tile"] == "1m"
        assert response.json()["candidates"][0]["safe_seats"] == [1]
        for invalid in (
            {"rivers": [[]]},
            {"riichi": [0, 0, 0, 0]},
            {"indicators": ["1p"] * 6},
            {"unknown": 1},
        ):
            assert send(invalid).status_code == 422
        for empty in (None, {}):
            reply = send(empty).json()
            assert not reply["context_used"]
            assert reply["candidates"][0]["tile"] == "E"
            assert not reply["candidates"][0]["safety"]
            assert reply["candidates"][0]["safe_seats"] == []

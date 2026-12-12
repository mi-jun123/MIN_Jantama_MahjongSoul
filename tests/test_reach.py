"""The sidebar sees a discard candidate and partial public facts, not action buttons."""

import pytest

from quehun.context import TableContext
from quehun.hand import analyze_hand
from quehun.reach import advise_riichi

TWO_SIDED = "1m 2m 3m 4p 5pr 6p 7m 8m 9m 3s 4s E E N".split()
SEVEN_PAIRS = "1m 1m 4m 4m 8m 8m 3p 3p 7s 7s P P 5sr E".split()
ORPHANS = "1m 9m 1p 9p 1s 9s E S W N P F C".split()


def first(hand=TWO_SIDED, context=None, **kwargs):
    return analyze_hand(hand, context=context, **kwargs)["candidates"][0]


def decision(hand=TWO_SIDED, context=None):
    candidate = first(hand, context)
    result = advise_riichi(hand, candidate, context)
    assert set(result) == {"action", "discard", "reason"}
    assert result["discard"] == candidate["tile"]
    assert "游戏允许立直" in result["reason"]
    assert not any(s in result["reason"] for s in ("牌山", "默听可和", "点数", "绝对安全"))
    return result["action"], result["reason"]


@pytest.mark.parametrize("discard", ["N", "5mr"])
def test_two_sided_tenpai_is_conditional_and_keeps_the_exact_discard(discard):
    hand = [*TWO_SIDED[:-1], discard]
    assert first(hand)["tile"] == discard
    action, reason = decision(hand)
    assert action == "riichi"
    assert "2 种" in reason and "至多 8 张未见" in reason


def test_narrow_or_limited_waits_ask_for_a_check_without_assuming_damaten():
    closed_wait = [*TWO_SIDED[:10], "5s", *TWO_SIDED[11:]]
    assert decision(closed_wait)[0] == "check"
    assert decision(context=TableContext(rivers=[[], ["2s"] * 2, ["5s", "5sr"], []]))[0] == "check"
    action, reason = decision(SEVEN_PAIRS)
    assert action == "check" and "七对子" in reason and "3 张" in reason


@pytest.mark.parametrize("extra", ["C", "1m"])
def test_kokushi_thirteen_sided_and_single_wait_do_not_encourage_riichi(extra):
    hand = [*ORPHANS[:-1], extra, "5p"]
    action, reason = decision(hand)
    assert action == "hold" and "国士无双" in reason


@pytest.mark.parametrize("own_five", ["5s", "5sr"])
def test_a_discarded_exhausted_wait_still_makes_the_other_wait_furiten(own_five):
    others = ["5s"] * 3 + ["5sr"]
    others.remove(own_five)
    table = TableContext(rivers=[[own_five], others, [], []])
    assert first(context=table)["improvements"] == [{"tile": "2s", "count": 4}]
    action, reason = decision(context=table)
    assert action == "hold" and "振听" in reason


@pytest.mark.parametrize(
    "tiles", ["1m 1m 9m 9m 1p 1p 9p 9p 1s 1s 9s 9s E S", "E E E S S S W W W N N N C P"]
)
def test_all_terminals_and_honors_is_not_enough_to_claim_kokushi(tiles):
    assert "国士无双" not in decision(tiles.split())[1]


def test_remaining_copies_are_capped_by_both_candidate_and_current_table():
    old = first()
    full = TableContext(rivers=[[], ["2s"] * 4, ["5s"] * 3 + ["5sr"], []])
    result = advise_riichi(TWO_SIDED, old, full)
    assert result["action"] == "hold" and "见尽" in result["reason"]
    # Zero remaining copies must also work when the ranking already knows
    # about exposed tiles not present in a separate table observation.
    exhausted = dict(old, ukeire=0, improvements=[])
    assert advise_riichi(TWO_SIDED, exhausted)["action"] == "hold"
    limited = first(visible=["2s"] * 3 + ["5s"] * 3 + ["5sr"])
    assert limited["ukeire"] == 1
    assert advise_riichi(TWO_SIDED, limited)["action"] == "hold"


@pytest.mark.parametrize("threats", [2, 3])
def test_multi_riichi_keeps_defence_even_if_this_discard_is_genbutsu(threats):
    context = TableContext(
        riichi=[1 <= seat <= threats for seat in range(4)],
        rivers=[["N"] if 1 <= seat <= threats else [] for seat in range(4)],
    )
    action, reason = decision(context=context)
    assert action == "hold" and f"{threats} 家立直" in reason


def test_chasing_riichi_checks_only_the_threats_own_river_and_merges_red_fives():
    hand = [*TWO_SIDED[:-1], "5mr"]
    other = TableContext(riichi=[False, True, False, False], rivers=[[], [], ["5m"], []])
    same = TableContext(riichi=[False, True, False, False], rivers=[[], ["5m"], [], []])
    assert decision(hand, other)[0] == "hold"
    action, reason = decision(hand, same)
    assert action == "check" and "立直家现物" in reason


def test_conflicting_observation_cannot_trigger_positive_advice():
    table = TableContext(indicators=["5pr"], riichi=[False, True, False, False])
    action, reason = decision(context=table)
    assert action == "check" and "冲突" in reason and "现物" not in reason


def test_no_call_for_open_incomplete_non_tenpai_complete_or_already_declared_hands():
    best = first()
    opened = "1m 2m 3m 2p 3p 4p 3s 4s E E 9m".split()
    far = "1m 3m 4m 7m 9m 1p 3p 4p 9p 5sr 8s 9s P E".split()
    assert first(opened)["shanten"] == 0
    assert advise_riichi(opened, first(opened)) is None
    assert advise_riichi(TWO_SIDED, best, TableContext(melds=["C"] * 3)) is None
    assert advise_riichi(TWO_SIDED, best, TableContext(riichi=[True, False, False, False])) is None
    assert advise_riichi(TWO_SIDED[:-1], best) is None
    assert advise_riichi(far, first(far)) is None
    assert advise_riichi(far, dict(first(far), shanten=0)) is None
    assert advise_riichi([*TWO_SIDED[:-1], "2s"], dict(best, tile="2s")) is None
    assert advise_riichi(TWO_SIDED, dict(best, index=-1)) is None
    assert advise_riichi(TWO_SIDED, dict(best, tile="5mr")) is None

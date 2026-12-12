"""Conservative open-hand routes, with and without confirmed wind metadata."""

import pytest
from pydantic import ValidationError

from quehun.calls import advise_call
from quehun.context import TableContext

WIND = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p E E 9m".split()
PAIRS = "1m 1m 1m 4p 4p 4p 7s 7s 8s 8s E E 9p".split()


@pytest.mark.parametrize("field", ["seat_wind", "round_wind"])
def test_winds_are_optional_metadata_not_extra_visible_honors(field):
    assert field not in TableContext().model_dump(exclude_none=True)
    assert TableContext().model_dump()[field] is None
    table = TableContext(**{field: "N"})
    assert table.visible == []
    assert table.model_dump(exclude_none=True)[field] == "N"
    for invalid in ("P", "1z", "东", "e", 0, True):
        with pytest.raises(ValidationError):
            TableContext(**{field: invalid})


@pytest.mark.parametrize("wind", "ESWN")
@pytest.mark.parametrize(
    ("fields", "label"),
    [(("seat_wind",), "自风"), (("round_wind",), "场风"), (("seat_wind", "round_wind"), "连风牌")],
)
def test_only_confirmed_wind_values_enable_yakuhai(wind, fields, label):
    hand = [wind if t == "E" else t for t in WIND]
    table = TableContext(**dict.fromkeys(fields, wind))
    result = advise_call(hand, wind, 2, table)
    assert result["action"] == "pon" and result["consumed"] == [wind, wind]
    assert label in result["reason"]
    assert ("连风" in result["reason"]) == (len(fields) == 2)
    assert (result["discard"], result["shanten"], result["ukeire"]) == ("9m", 0, 8)


@pytest.mark.parametrize(
    "table",
    [
        TableContext(),
        TableContext(seat_wind="W"),
        TableContext(round_wind="S"),
        TableContext(seat_wind="N", round_wind="W", indicators=["N"]),  # East is dora only.
    ],
)
def test_unknown_and_guest_winds_do_not_grant_yakuhai(table):
    result = advise_call(WIND, "E", 1, table)
    assert result["action"] == "pass" and "未确认有役" in result["reason"]


def test_concealed_wind_triplet_or_existing_kan_qualifies_but_a_pair_does_not():
    pair = "1m 2m 3m 1p 2p 3p 4p 5p 6s 7s E E 9m".split()
    assert advise_call(pair, "6p", 3, TableContext(seat_wind="E"))["action"] == "pass"
    triplet = "E E E 1m 2m 3m 6s 7s 4p 4p 3p 4p 9m".split()
    result = advise_call(triplet, "5p", 3, TableContext(seat_wind="E"))
    assert result["action"] == "chi" and "自风" in result["reason"]
    short = "1m 4m 1p 6s 8p 8s 7s 3p 4p 5p".split()
    result = advise_call(short, "6p", 3, TableContext(round_wind="E", melds=["E"] * 4))
    assert result["action"] == "chi" and "场风" in result["reason"]
    assert result["consumed"] == ["4p", "5p"] and result["discard"] == "1m"  # 3p forbidden


def test_wind_never_overrides_win_check_own_riichi_or_furiten():
    ron = "1m 2m 3m 1p 2p 3p 6s 7s 8s 4p 4p E E".split()
    table = TableContext(round_wind="E", seat_wind="E")
    result = advise_call(ron, "E", 3, table)
    assert result["action"] == "check" and "荣和" in result["reason"]
    table.riichi[0] = True
    assert advise_call(WIND, "E", 3, table) is None
    table.riichi[0] = False
    table.rivers[0].append("5sr")
    assert advise_call(WIND, "E", 3, table)["action"] == "pass"


def test_toitoi_requires_an_immediate_wait_and_can_use_a_known_kan():
    quad = TableContext(melds="5pr 5p 5p 5p".split())
    for hand, table in [(PAIRS, TableContext()), (PAIRS[:3] + PAIRS[6:], quad)]:
        result = advise_call(hand, "E", 1, table)
        assert result["action"] == "pon" and result["discard"] == "9p"
        assert "对对和" in result["reason"] and "风" not in result["reason"]
        assert (result["pass_shanten"], result["shanten"], result["ukeire"]) == (1, 0, 4)
    far = "1m 1m 1m 4p 4p 4p 7s 8s E E 9p 1p 1s".split()
    assert advise_call(far, "E", 1)["action"] == "pass"


def test_toitoi_does_not_count_sequence_only_waits_but_furiten_still_checks_them():
    hand = "1m 1m 1m 2m 2m 2m 3m 3m 3m 4m 9p 9p W".split()
    result = advise_call(hand, "9p", 3)
    # 1m through 5m complete the shape. Only 4m completes all triplets.
    assert result["action"] == "pon" and result["discard"] == "W"
    assert result["ukeire"] == 3 and "对对和" in result["reason"]
    own_five = TableContext(rivers=[["5mr"], [], [], []])
    # A prior red-five discard forces the alternate single wait on West.
    assert advise_call(hand, "9p", 3, own_five)["discard"] == "4m"
    own_five.rivers[0].append("W")
    assert advise_call(hand, "9p", 3, own_five)["action"] == "pass"


def test_a_chi_or_ambiguous_flattened_melds_cannot_establish_toitoi():
    hand = "1m 1m 1m 6p 6p 6p 8s 8s 8s 3m 4m E N".split()
    assert advise_call(hand, "5m", 3)["action"] == "pass"
    # The prior sets may be three copies of 123m rather than three pon.
    ambiguous = TableContext(melds="1m 1m 1m 2m 2m 2m 3m 3m 3m".split())
    assert advise_call(["E", "E", "7s", "9p"], "E", 1, ambiguous)["action"] == "pass"


def test_toitoi_preserves_known_wait_and_defence_constraints():
    exhausted = TableContext(rivers=[[], ["7s", "7s", "8s", "8s"], [], []])
    assert advise_call(PAIRS, "E", 3, exhausted)["action"] == "pass"
    threat = TableContext(riichi=[False, True, False, False])
    assert advise_call(PAIRS, "E", 3, threat)["action"] == "pass"
    threat.rivers[1].append("9p")
    assert advise_call(PAIRS, "E", 3, threat)["action"] == "pon"

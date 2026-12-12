import pytest

from quehun.ranking import GOLD_SOUTH


@pytest.mark.parametrize(
    "seat,scores,expected",
    [
        (0, [43_000, 26_000, 20_000, 11_000], 113),
        (2, [43_000, 26_000, 20_100, 10_900], -9),
        (1, [25_000, 25_000, 25_000, 25_000], 45),
        (3, [25_000, 25_000, 25_000, 25_000], -115),
        (3, [42_000, 34_000, 24_200, -200], -140),
        (0, [25_100, 25_000, 25_000, 24_900], 96),
    ],
)
def test_gold_south(seat, scores, expected):
    assert GOLD_SOUTH["雀杰", 2].points(scores, seat) == expected


def test_change_settlement_without_changing_model():
    push, fold = [0.1, 0.3, 0.45, 0.15], [0.1, 0.2, 0.6, 0.1]
    first, third = GOLD_SOUTH["雀杰", 1], GOLD_SOUTH["雀杰", 3]
    assert first.expected(push, 0) > first.expected(fold, 0)
    assert third.expected(push, 0) < third.expected(fold, 0)
    assert GOLD_SOUTH["雀豪", 1].expected(push, 0) == pytest.approx(-6.25)


def test_reject_unsupported_data():
    p = GOLD_SOUTH["雀杰", 2]
    with pytest.raises(ValueError):
        p.points([35000] * 3, 1)
    for invalid in ([0, 0, 1], [1, 2, 3, 4], [0.5, 0.5, -0.1, 0.1]):
        with pytest.raises(ValueError):
            p.expected(invalid, 0)

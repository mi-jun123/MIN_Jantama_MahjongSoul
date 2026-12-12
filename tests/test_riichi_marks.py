"""Geometric scoreboard checks with artificial colored bars and blocks."""

import pytest

Image = pytest.importorskip("PIL.Image")
marks = pytest.importorskip("quehun.riichi_marks")
pytestmark = pytest.mark.vision

_DARK = (55, 48, 63)
_SLOTS = ((-30, 71, 30, 81), (98, -22, 111, 22), (-30, -75, 30, -65), (-111, -22, -98, 22))
_LAMPS = ((-30, 58, 30, 67), (83, -26, 94, 26), (-30, -60, 30, -52), (-94, -26, -83, 26))


def _paint(image, box, color):
    x, y, right, bottom = box
    image.paste(color, (720 + x, 316 + y, 720 + right, 316 + bottom))


def _board(active=(), color=(234, 238, 235), felt=(229, 215, 192)):
    image = Image.new("RGB", (1440, 810), felt)
    _paint(image, (-118, -80, 118, 86), _DARK)
    for y in (-21, 7):
        for x in range(-28, 27, 8):
            _paint(image, (x, y, x + 6, y + 15), (51, 146, 167))
    for box in ((-23, 43, 23, 47), (-23, -45, 23, -41), (62, -21, 66, 21), (-66, -21, -62, 21)):
        _paint(image, box, (223, 162, 63))
    for seat in active:
        _paint(image, _SLOTS[seat], color)
    return image


@pytest.mark.parametrize("seat", range(4))
def test_each_seat_in_player_right_opposite_left_order(seat):
    board = _board([seat])
    _paint(board, _LAMPS[(seat + 1) % 4], (248, 199, 83))
    assert marks.read_riichi_marks(board) == [i == seat for i in range(4)]


def test_decorations_on_both_sides_and_textured_gold_bar():
    image = _board([1], (251, 168, 180))
    _paint(image, (-111, -26, -98, 26), (245, 225, 87))
    _paint(image, (-108, -4, -102, 4), (201, 122, 30))
    assert marks.read_riichi_marks(image) == [False, True, False, True]


@pytest.mark.parametrize("light", [(248, 177, 72), (254, 229, 99)])
def test_turn_lamps_and_flat_orange_strips_are_not_evidence(light):
    image = _board()
    for lamp in _LAMPS:
        _paint(image, lamp, light)
    assert marks.read_riichi_marks(image) == [False] * 4
    for slot in _SLOTS:
        _paint(image, slot, light)
    assert marks.read_riichi_marks(image) == [False] * 4


def test_bright_table_or_small_animations_do_not_form_sticks():
    image = _board(felt=(255, 255, 255))
    _paint(image, (-30, 72, 30, 100), (255, 255, 255))
    _paint(image, (97, -6, 114, 6), (239, 190, 167))
    assert marks.read_riichi_marks(image) == [False] * 4


def test_locates_scaled_board_with_asymmetric_browser_margins():
    image = Image.new("RGB", (1440, 810), (31, 31, 38))
    image.paste(_board([3]).resize((1248, 702), Image.Resampling.BILINEAR), (119, 108))
    center = marks.locate_scoreboard(image)
    assert center is not None
    x, y, scale = center
    assert x == pytest.approx(743, abs=3)
    assert y == pytest.approx(382, abs=3)
    assert scale == pytest.approx(1248 / 1440, abs=0.025)
    assert marks.read_riichi_marks(image) == [False, False, False, True]


def test_requires_two_display_rows_and_four_recognizable_scores():
    for region in [(-30, -23, 30, 0), (50, -24, 79, 24), (-128, -94, 129, 90)]:
        image = _board([0, 2])
        _paint(image, region, _DARK)
        assert marks.locate_scoreboard(image) is None
        assert marks.read_riichi_marks(image) == [False] * 4


def test_reads_only_center_and_abstains_on_invalid_dimensions():
    image = _board([0, 2])
    canvas = Image.new("RGB", image.size, "black")
    canvas.paste(image.crop((360, 146, 1080, 664)), (360, 146))
    assert marks.read_riichi_marks(canvas) == [True, False, True, False]
    for size in ((384, 216), (1440, 240), (810, 1440)):
        assert marks.read_riichi_marks(canvas.resize(size)) == [False] * 4

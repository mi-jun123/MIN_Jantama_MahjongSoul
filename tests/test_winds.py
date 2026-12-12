"""Artificial scoreboard cues, without any game or user images."""

from io import BytesIO

import pytest

Image = pytest.importorskip("PIL.Image")
winds = pytest.importorskip("quehun.winds")
pytestmark = pytest.mark.vision


def _box(image, x, y, x2, y2, rgb):
    image.paste(rgb, (720 + x, 316 + y, 720 + x2, 316 + y2))


def _board(dealers=(0,), label="E"):
    image = Image.new("RGB", (1440, 810), "black")
    _box(image, -135, -98, 136, 92, (49, 44, 58))
    for index, (x, y) in enumerate(((-103, 70), (103, 70), (95, -66), (-95, -66))):
        dealer = index in dealers
        _box(image, x - 18, y - 12, x + 18, y + 12, (158, 33, 46) if dealer else (28, 32, 69))
        ink = (17, 13, 19) if dealer else (182, 177, 177)
        _box(image, x - 11, y - 5, x + 11, y + 3, ink)
        _box(image, x - 2, y - 8, x + 2, y + 8, ink)
    for rect in ((-23, 43, 23, 47), (-23, -45, 23, -41), (62, -21, 66, 21), (-66, -21, -62, 21)):
        _box(image, *rect, (223, 162, 63))
    cyan = (51, 146, 167)
    for x in range(-28, 27, 8):
        _box(image, x, 7, x + 6, 22, cyan)
    # Three coarse glyphs with a central digit and a different lower stroke for each wind.
    _box(image, -30, -22, -13, -11, cyan)
    if label == "E":
        _box(image, -23, -14, -20, -4, cyan)
    elif label == "S":
        _box(image, -30, -12, -26, -4, cyan)
        _box(image, -16, -14, -12, -4, cyan)
        _box(image, -18, -18, -13, -16, (49, 44, 58))
    _box(image, -2, -22, 2, -4, cyan)
    _box(image, 10, -22, 27, -14, cyan)
    _box(image, 23, -14, 27, -4, cyan)
    _box(image, 26, -14, 30, -10, cyan)
    return image


@pytest.mark.parametrize(("dealer", "expected"), list(enumerate("ENWS")))
@pytest.mark.parametrize("wind", ["E", "S"])
def test_one_dealer_and_complete_round_label(dealer, expected, wind):
    assert winds.read_winds(_board((dealer,), wind)) == {"seat_wind": expected, "round_wind": wind}


@pytest.mark.parametrize("dealers", [(), (0, 1), (1, 2, 3)])
def test_require_one_dealer(dealers):
    assert winds.read_winds(_board(dealers)) == {}


@pytest.mark.parametrize("color", [(158, 33, 46), (220, 187, 75), (0, 0, 0), (178, 179, 199)])
@pytest.mark.parametrize("x", [-103, 103])
def test_reject_solid_color_covers_and_missing_badges(color, x):
    image = _board()
    _box(image, x - 17, 58, x + 17, 82, color)
    assert winds.read_winds(image) == {}


def test_unknown_round_still_returns_a_supported_seat():
    assert winds.read_winds(_board((2,), None)) == {"seat_wind": "W"}
    image = _board((1,), "S")
    # A round-shaped blob without the expected suffix cannot determine a wind.
    _box(image, 10, -22, 30, -4, (51, 146, 167))
    assert winds.read_winds(image) == {"seat_wind": "N"}


def test_ambiguous_round_with_both_outer_walls_and_central_stem():
    image = _board()
    _box(image, -30, -12, -26, -4, (51, 146, 167))
    _box(image, -16, -14, -12, -4, (51, 146, 167))
    assert winds.read_winds(image) == {"seat_wind": "E"}


def test_closed_lower_box_must_not_be_taken_for_south():
    image = _board((1,), "S")
    _box(image, -30, -7, -12, -4, (51, 146, 167))
    assert winds.read_winds(image) == {"seat_wind": "N"}


def test_only_center_is_needed_and_invalid_frames_are_ignored():
    image = _board((3,), "S")
    canvas = Image.new("RGB", image.size, (202, 30, 34))
    rect = (360, 146, 1080, 664)
    canvas.paste(image.crop(rect), rect[:2])
    assert winds.read_winds(canvas) == {"seat_wind": "S", "round_wind": "S"}
    for size in ((1440, 810), (1440, 225), (288, 162), (810, 1440)):
        assert winds.read_winds(Image.new("RGB", size)) == {}


def test_offset_scoreboard_with_side_bars_and_jpeg_compression():
    canvas = Image.new("RGB", (1440, 810))
    scaled = _board((3,), "S").resize((1238, 697), Image.Resampling.BILINEAR)
    canvas.paste(scaled, (113, 80))
    stream = BytesIO()
    canvas.save(stream, format="JPEG", quality=94)
    stream.seek(0)
    with Image.open(stream) as image:
        assert winds.read_winds(image) == {"seat_wind": "S", "round_wind": "S"}

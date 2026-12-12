"""Independent vector drawings of the display. No game assets or network needed."""

from io import BytesIO

import pytest

Image = pytest.importorskip("PIL.Image")
ImageDraw = pytest.importorskip("PIL.ImageDraw")
read_scoreboard = pytest.importorskip("quehun.scoreboard").read_scoreboard
pytestmark = pytest.mark.vision

_SCORES = ("25000", "23000", "22000", "30000")
_PATHS = {
    "1": [(6, 24), (38, 12), (38, 95)],
    "2": [(9, 30), (15, 17), (36, 10), (55, 15), (62, 30), (58, 42), (10, 84), (10, 88), (67, 88)],
    "3": [
        (9, 30),
        (15, 17),
        (36, 10),
        (55, 15),
        (61, 30),
        (55, 42),
        (34, 48),
        (58, 55),
        (64, 72),
        (55, 85),
        (36, 90),
        (16, 83),
        (9, 70),
    ],
    "5": [
        (64, 12),
        (14, 12),
        (13, 45),
        (35, 40),
        (55, 45),
        (65, 62),
        (59, 80),
        (36, 90),
        (16, 83),
        (9, 70),
    ],
}
_DARK = (49, 44, 58)
_GOLD = (224, 170, 76)
_CYAN = (51, 146, 167)


def _line(text, width, height, color):
    layer = Image.new("RGB", (80 * len(text), 100), _DARK)
    draw = ImageDraw.Draw(layer)
    for i, digit in enumerate(text):
        x = i * 80
        if digit == "0":
            draw.ellipse((x + 5, 3, x + 71, 95), color)
            draw.ellipse((x + 20, 17, x + 56, 81), _DARK)
        elif digit == "?":
            draw.rectangle((x + 9, 5, x + 68, 95), color)
        else:
            points = [(x + dx, y) for dx, y in _PATHS[digit]]
            draw.line(points, color, 17 if digit == "1" else 15, joint="curve")
    return layer.resize((width, height), Image.Resampling.BILINEAR)


def _board(scores=_SCORES, remaining="00", kyoku="1"):
    panel = Image.new("RGB", (290, 220), _DARK)
    for i, (x, y) in enumerate(((42, 180), (248, 180), (240, 44), (50, 44))):
        badge = (158, 33, 46) if i == 0 else (28, 32, 69)
        label = (17, 13, 19) if i == 0 else (182, 177, 177)
        panel.paste(badge, (x - 18, y - 12, x + 18, y + 12))
        panel.paste(label, (x - 11, y - 5, x + 11, y + 3))
        panel.paste(label, (x - 2, y - 8, x + 2, y + 8))
    for x in (116, 156):
        panel.paste(_CYAN, (x, 88, x + 18, 107))
    panel.paste(_CYAN, (116, 117, 134, 132))
    if kyoku == "1":
        ImageDraw.Draw(panel).line([(139, 92), (146, 90), (141, 105)], _CYAN, 4)
    else:
        panel.paste(_line(kyoku, 18, 18, _CYAN), (135, 88))
    panel.paste(_line(remaining, 35, 15, _CYAN), (138, 117))
    strips = [(145, 155, 60, 15), (208, 109, 40, 21), (143, 67, 57, 14), (82, 111, 40, 21)]
    for seat, (points, (x, y, w, h)) in enumerate(zip(scores, strips, strict=True)):
        strip = _line(points, round(w * len(points) / 5), h, _GOLD).rotate(90 * seat, expand=True)
        panel.paste(strip, (x - strip.width // 2, y - strip.height // 2))
    image = Image.new("RGB", (1440, 810), "black")
    image.paste(panel, (575, 205))
    return image


@pytest.mark.parametrize("remaining", ["00", "01", "10"])
def test_four_directions_and_draw_count(remaining):
    assert read_scoreboard(_board(remaining=remaining)) == {
        "scores": [25000, 23000, 22000, 30000],
        "remaining": int(remaining),
        "kyoku": 1,
    }


@pytest.mark.parametrize(
    "scores", [("30000",) * 4, ("25000",) * 4, ("23000", "23000", "23000", "30000")]
)
def test_both_starting_totals_and_unpaid_riichi_deposit(scores):
    assert read_scoreboard(_board(scores))["scores"] == list(map(int, scores))


def test_masked_jpeg_roundtrip():
    data = BytesIO()
    _board().save(data, "JPEG", quality=94)
    data.seek(0)
    with Image.open(data) as decoded:
        assert read_scoreboard(decoded) == {
            "scores": list(map(int, _SCORES)),
            "remaining": 0,
            "kyoku": 1,
        }


@pytest.mark.parametrize("bad", ["3?000", "20000", "30200", "30010", "03000"])
def test_no_partial_or_reconstructed_score_from_three_readable_seats(bad):
    assert read_scoreboard(_board((*_SCORES[:3], bad))) == {"remaining": 0, "kyoku": 1}


def test_independent_rejection_of_unreadable_center_digits():
    assert read_scoreboard(_board(kyoku="?")) == {"scores": list(map(int, _SCORES)), "remaining": 0}
    assert read_scoreboard(_board(remaining="?0")) == {"scores": list(map(int, _SCORES)), "kyoku": 1}


def test_missing_fourth_player_unsupported_layout_and_empty_frame():
    image = _board()
    image.paste(_DARK, (600, 232, 642, 264))
    assert read_scoreboard(image) == {}
    assert read_scoreboard(_board().resize((360, 180))) == {}
    assert read_scoreboard(Image.new("RGB", (1440, 810), _GOLD)) == {}


def test_upscaling_a_blurry_input_does_not_make_digits_reliable():
    small = _board().resize((480, 270), Image.Resampling.BILINEAR)
    enlarged = small.resize((1440, 810), Image.Resampling.BILINEAR)
    assert read_scoreboard(enlarged) == {}

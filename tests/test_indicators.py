"""Use synthetic patterns only. No screenshots, theme assets or network access."""

from io import BytesIO

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
faces = pytest.importorskip("quehun.faces")
indicators = pytest.importorskip("quehun.indicators")
pytestmark = pytest.mark.vision


def _symbols(seed):
    rng = np.random.default_rng(seed)
    symbols = {}
    for label in faces.LABELS:
        data = np.full((56, 39, 3), 222, dtype=np.uint8)
        if label != "P":
            for cell in rng.choice(35, size=13, replace=False):
                y, x = divmod(int(cell), 5)
                ink = (188, 18, 26) if label.endswith("r") else (25, 45, 39)
                data[7 + y * 6 : 12 + y * 6, 5 + x * 6 : 10 + x * 6] = ink
        symbols[label] = Image.fromarray(data)
    return symbols


@pytest.fixture
def profiles(monkeypatch):
    sets = [_symbols(8), _symbols(37)]
    refs = np.stack([faces.features(list(symbols.values())) for symbols in sets])
    monkeypatch.setattr(faces, "references", lambda: refs)
    return sets


def _board(symbols, labels, left=21, top=40, back=(243, 145, 38)):
    board = Image.new("RGB", (1440, 810), "black")
    for i in range(5):
        label = labels[i] if i < len(labels) else None
        if label is None:
            tile = Image.new("RGB", (39, 56), back)
            tile.paste((229, 229, 229), (8, 19, 28, 36))
        else:
            tile = symbols[label]
        board.paste(tile, (left + 42 * i, top))
    return board


@pytest.mark.parametrize("theme", [0, 1])
def test_all_labels_are_indicators_without_successor_conversion(profiles, theme):
    for label in faces.LABELS:
        assert indicators.read_indicators(_board(profiles[theme], [label])) == [label]


@pytest.mark.parametrize("count", range(1, 6))
def test_order_duplicates_red_fives_and_decorated_backs(profiles, count):
    labels = ["5mr", "5pr", "5sr", "N", "N"][:count]
    image = _board(profiles[1], labels, left=25, top=34, back=(134, 18, 22))
    assert indicators.read_indicators(image) == labels


@pytest.mark.parametrize("width", [720, 960, 1280, 1440, 1920])
def test_proportional_jpeg_corner_with_slight_offset(profiles, width):
    labels = ["P", "8s"]
    board = _board(profiles[0], labels, left=19, top=37)
    board = board.resize((width, width * 9 // 16), Image.Resampling.BILINEAR)
    raw = BytesIO()
    board.save(raw, format="JPEG", quality=94)
    with Image.open(raw) as decoded:
        assert indicators.read_indicators(decoded) == labels


def test_other_regions_cannot_influence_the_answer(profiles):
    image = _board(profiles[1], ["C", "F"])
    image.paste("white", (288, 0, 1440, 810))
    image.paste("green", (0, 162, 288, 810))
    assert indicators.read_indicators(image) == ["C", "F"]


@pytest.mark.parametrize("labels", [[], [None, "S"], ["N", None, "W"], ["5mr"] * 2, ["9p"] * 5])
def test_rejects_gaps_and_impossible_indicator_sets(profiles, labels):
    assert indicators.read_indicators(_board(profiles[0], labels)) == []


def test_rejects_unknown_ambiguous_or_masked_later_slots(profiles):
    image = _board(profiles[0], ["1m", "2m"])
    refs = faces.references()
    refs[0, 2] = refs[0, 1]
    assert indicators.read_indicators(image) == []
    image.paste(_symbols(132)["2m"], (63, 40))
    assert indicators.read_indicators(image) == []
    image.paste("black", (63, 40, 102, 96))
    assert indicators.read_indicators(image) == []


def test_empty_missing_reference_and_invalid_layouts(profiles, monkeypatch):
    for color in ("black", "white", "gray"):
        assert indicators.read_indicators(Image.new("RGB", (1440, 810), color)) == []
    image = _board(profiles[1], ["1s"])
    for size in ((320, 180), (1440, 250), (810, 1440)):
        assert indicators.read_indicators(image.resize(size)) == []
    monkeypatch.setattr(faces, "references", lambda: None)
    assert indicators.read_indicators(image) == []

"""Synthetic silhouettes and ink only. No player screenshots or game assets."""

from io import BytesIO

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
faces = pytest.importorskip("quehun.faces")
melds = pytest.importorskip("quehun.melds")
pytestmark = pytest.mark.vision


def _patterns(seed):
    rng = np.random.default_rng(seed)
    symbols = {}
    for label in faces.LABELS:
        paper = np.full((68, 42, 3), 222, dtype=np.uint8)
        if label != "P":
            for cell in rng.choice(35, size=13, replace=False):
                row, col = divmod(int(cell), 5)
                ink = (180, 16, 23) if label.endswith("r") else (24, 35, 30)
                paper[14 + row * 6 : 19 + row * 6, 6 + col * 6 : 11 + col * 6] = ink
        symbols[label] = Image.fromarray(paper)
    return symbols


@pytest.fixture
def profiles(monkeypatch):
    sets = [_patterns(42), _patterns(67)]
    refs = np.stack([faces.features(list(symbols.values())) for symbols in sets])
    monkeypatch.setattr(faces, "references", lambda: refs)
    return sets


def _strip(symbols, labels, horizontal, *, stacked=False, right=1368, base=188, ledge=True):
    image = Image.new("RGB", (1440, 228), (28, 48, 68))
    for i in reversed(range(len(labels))):
        sideways = i in horizontal
        face = Image.new("RGB", (40, 60), (222, 222, 222))
        face.paste(symbols[labels[i]], (1, -7) if sideways else (0, -10))
        if sideways:
            face = face.transpose(Image.Transpose.ROTATE_90)
        w, h = (66, 43) if sideways else (49, 57)
        face = face.resize((w, h))
        left = right - w
        slope = ((left + right) / 2 - 720) * 0.65 / 1440
        for y in range(h):
            x = left - round((h - y - 2) * slope)
            image.paste(face.crop((0, y, w, y + 1)), (x, base - h + y))
        if ledge:
            image.paste((180, 179, 181), (left, base, right, base + 8))
        if stacked and sideways:
            image.paste("white", (left - 14, base - 2 * h, right - 14, base - h - 3))
        right = left - 5
    return image


@pytest.mark.parametrize("theme", [0, 1])
@pytest.mark.parametrize("called", [0, 1, 2])
def test_pon_still_visible_after_the_next_draw(profiles, theme, called):
    image = _strip(profiles[theme], ["N"] * 3, {called})
    for n in (10, 11):
        assert melds.read_melds(image, n) == ["N"] * 3


@pytest.mark.parametrize("width", [720, 960, 1200, 1440, 1920])
def test_mixed_calls_red_identity_and_compressed_resizing(profiles, width):
    labels = ["5pr", "4p", "6p", "5s", "5sr", "5s"]
    image = _strip(profiles[0], labels, {0, 4})
    raw = BytesIO()
    image.resize((width, round(width * 0.158))).save(raw, format="JPEG", quality=94)
    with Image.open(raw) as frame:
        assert melds.read_melds(frame, 8) == labels


@pytest.mark.parametrize("groups", [1, 2, 3, 4])
def test_all_or_nothing_count_check(profiles, groups):
    labels = [tile for tile in "PFCW"[:groups] for _ in range(3)]
    image = _strip(profiles[1], labels, set(range(0, len(labels), 3)))
    for count in range(1, 15):
        expected = labels if count in (13 - len(labels), 14 - len(labels)) else []
        assert melds.read_melds(image, count) == expected


@pytest.mark.parametrize(
    ("labels", "horizontal"),
    [
        (["N"] * 4, {1}),
        (["N"] * 3, set()),
        (["N"] * 3, {0, 2}),
        (["N", "E", "W"], {0}),
        (["1m", "2m", "4m"], {0}),
        (["1m", "2p", "3m"], {0}),
        (["1s", "2s", "3s"], {1}),
        (["5mr", "5mr", "5m"], {2}),
        (["W"] * 6, {0, 3}),
        (["5p"] * 3 + ["4p", "5p", "6p"], {1, 3}),
    ],
)
def test_invalid_shape_or_impossible_inventory(profiles, labels, horizontal):
    image = _strip(profiles[0], labels, horizontal)
    assert melds.read_melds(image, 8 if len(labels) >= 6 else 11) == []


@pytest.mark.parametrize("kwargs", [{"stacked": True}, {"base": 80}, {"right": 850}, {"ledge": False}])
def test_rejects_added_kan_river_and_upright_geometry(profiles, kwargs):
    image = _strip(profiles[0], ["C"] * 3, {2}, **kwargs)
    assert melds.read_melds(image, 10) == []


def test_ambiguous_hidden_or_unknown_label_rejects_the_whole_row(profiles, monkeypatch):
    labels = ["N"] * 3 + ["W"] * 3
    image = _strip(profiles[1], labels, {1, 5})
    assert melds.read_melds(image, 7) == labels
    hidden = image.copy()
    hidden.paste("black", (1010, 135, 1050, 188))
    assert melds.read_melds(hidden, 7) == []
    assert melds.read_melds(_strip(_patterns(91), labels, {1, 5}), 7) == []
    refs = faces.references()
    refs[1, faces.LABELS.index("E")] = refs[1, faces.LABELS.index("N")]
    assert melds.read_melds(image, 7) == []
    monkeypatch.setattr(faces, "references", lambda: None)
    assert melds.read_melds(image, 7) == []


def test_empty_or_truncated_strip(profiles):
    for size in ((1440, 200), (1440, 55), (300, 55)):
        for color in ("black", "white", "gray"):
            assert melds.read_melds(Image.new("RGB", size, color), 11) == []

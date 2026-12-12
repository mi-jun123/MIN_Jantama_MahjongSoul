"""Synthetic feature tests for raised tiles, uncertain decisions and failover."""

from io import BytesIO
from types import SimpleNamespace

import pytest

from quehun import vision

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
faces = pytest.importorskip("quehun.faces")
pytestmark = pytest.mark.vision


def symbols():
    # Unrelated, synthetic code patterns. No game graphics or user frames.
    rng = np.random.default_rng(412)
    images = []
    for _ in faces.LABELS:
        pixels = np.full((90, 58, 3), 222, dtype=np.uint8)
        choices = rng.choice(48, size=13, replace=False)
        for cell in choices:
            y, x = divmod(int(cell), 6)
            pixels[8 + 9 * y : 16 + 9 * y, 5 + 8 * x : 12 + 8 * x] = (40, 60, 50)
        images.append(Image.fromarray(pixels))
    return images


def draw_row(patterns, indices, raised=(), height=30):
    row = Image.new("RGB", (990, 180), (70, 82, 91))
    for i, kind in enumerate(indices):
        if kind is not None:
            row.paste(
                patterns[kind],
                (55 + i * 60 + (18 if i == 13 else 0), 76 - (height if i in raised else 0)),
            )
    return row


def encoded(image, fmt="JPEG"):
    data = BytesIO()
    image.save(data, format=fmt, quality=94)
    return data.getvalue()


@pytest.mark.parametrize("height", [8, 15, 23, 30])
def test_hover_preserves_read_and_order_for_every_slot(monkeypatch, height):
    patterns = symbols()
    vectors = np.stack([faces.features(patterns)])
    monkeypatch.setattr(faces, "references", lambda: vectors)
    indices = [0, 1, 3, 8, 15, 16, 17, 22, 28, 29, 31, 34, 35, 36]
    expected = [faces.LABELS[i] for i in indices]
    for pos in range(14):
        image = draw_row(patterns, indices, {pos}, height)
        assert faces.fast_read(image) == expected
    assert faces.fast_read(draw_row(patterns, indices, {4, 5}, height)) == expected
    indices[5] = None
    assert faces.fast_read(draw_row(patterns, indices)) is None


def test_templates_confirm_confident_rows_and_reject_ambiguous(monkeypatch):
    patterns = symbols()
    vectors = np.stack([faces.features(patterns)])
    monkeypatch.setattr(faces, "references", lambda: vectors)
    assert len(set(faces.LABELS)) == 37
    for count in [1, 2, 4, 5, 7, 8, 10, 11, 13, 14]:
        image = draw_row(patterns, range(count))
        assert faces.fast_read(image) == list(faces.LABELS[:count])
    vectors[0, 2] = vectors[0, 1]
    assert faces.fast_read(image) is None
    monkeypatch.setattr(faces, "references", lambda: None)
    assert faces.fast_read(image) is None


def test_feature_files_do_not_load_pickle_or_invalid_vectors(tmp_path, monkeypatch):
    monkeypatch.setattr(faces, "model_dir", lambda: tmp_path)
    try:
        for array in (
            np.ones((2, 3)),
            np.ones((0, 37, 451)),
            np.full((1, 37, 451), np.nan),
            np.ones((1, 37, 451), dtype=object),
        ):
            np.savez(tmp_path / faces.FEATURE_FILE, vectors=array)
            faces.references.cache_clear()
            assert faces.references() is None
    finally:
        faces.references.cache_clear()


def test_red_five_color_is_not_determined_by_a_single_red_mark():
    box = SimpleNamespace(x1=0, y1=0, x2=48, y2=72)
    for name in ("5m", "5s", "5p"):
        normal = np.full((72, 48, 3), 220, dtype=np.uint8)
        normal[6:23, 12:34] = (20, 24, 24)
        normal[34:41, 16:31] = (180, 20, 30)
        assert not vision._red(Image.fromarray(normal), box, name)
        red = normal.copy()
        red[6:56, 8:39] = (188, 20, 20)
        assert vision._red(Image.fromarray(red), box, name)


def test_real_model_handles_empty_or_out_of_bounds_frames_without_action():
    pytest.importorskip("mahjong_detector")
    blank = encoded(Image.new("RGB", (640, 120), "black"))
    reading = vision.recognize(blank)
    assert not reading.tiles and reading.issue
    for invalid in (
        b"",
        b"abcd",
        encoded(Image.new("RGB", (150, 24))),
        encoded(Image.new("RGB", (2049, 100))),
    ):
        with pytest.raises(ValueError):
            vision.recognize(invalid)


def test_fast_path_bypasses_neural_detector_on_an_unambiguous_row(monkeypatch):
    pytest.importorskip("mahjong_detector")
    patterns = symbols()
    vectors = np.stack([faces.features(patterns)])
    monkeypatch.setattr(faces, "references", lambda: vectors)
    monkeypatch.setattr(vision, "_session", lambda: pytest.fail("Unnecessary neural inference"))
    result = vision.recognize(encoded(draw_row(patterns, range(14), {8})))
    assert result.tiles == list(faces.LABELS[:14]) and not result.issue


@pytest.mark.parametrize("count", [4, 5, 7, 8, 10, 11])
def test_short_hand_with_dense_ink_decorative_felt_and_a_pon(monkeypatch, count):
    patterns = symbols()
    # A dark horizontal stroke crosses most of the hand near its lower edge.
    # Exposed tiles to the right stop above that stroke and change the peak.
    for i in range(10):
        patterns[i].paste((50, 60, 60), (3, 75, 54, 78))
    vectors = np.stack([faces.features(patterns)])
    monkeypatch.setattr(faces, "references", lambda: vectors)
    for lift in ((), {2}):
        image = draw_row(patterns, range(count), lift)
        # An ornament with a tile's width and upper border in the adjacent gap.
        image.paste((213, 205, 188), (735, 59, 793, 107))
        image.paste((218, 218, 218), (815, 89, 974, 143))
        assert faces.fast_read(image) == list(faces.LABELS[:count])


@pytest.mark.parametrize("count", [1, 2, 4, 5, 7, 8, 10, 11])
def test_detector_excludes_smaller_calls_on_waiting_and_discard_frames(count):
    image = Image.new("RGB", (1120, 180), (60, 86, 91))

    def box(x, height):
        return SimpleNamespace(x1=x, x2=x + 52, y1=160 - height, y2=160, confidence=0.95, class_id=0)

    row = [box(60 + i * 57, 90) for i in range(count)]
    calls = [box(850 + i * 57, 72) for i in range(2)]
    assert vision._read_row(image, row + calls, ["3p"]) == vision.Reading(["3p"] * count)
    # Ordinary missing tiles with full-size neighbours still cause a refusal.
    gap = vision._read_row(image, row + [box(850, 90)], ["3p"])
    assert gap.issue and not gap.tiles

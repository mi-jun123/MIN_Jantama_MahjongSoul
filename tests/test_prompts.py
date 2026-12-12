"""Artificial ribbons, timers and river cells. No personal data or game assets."""

from io import BytesIO

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
faces = pytest.importorskip("quehun.faces")
rivers = pytest.importorskip("quehun.rivers")
prompts = pytest.importorskip("quehun.prompts")
pytestmark = pytest.mark.vision

COLORS = {
    "chi": (36, 130, 89),
    "pon": (17, 112, 161),
    "riichi": (180, 88, 19),
    "win": (153, 38, 32),
    "skip": (72, 72, 73),
    "unknown": (124, 37, 122),
}


def _strip(*actions, skip=True, timer=True, ink=True, narrow=False, skip_offset=0):
    base = Image.new("RGB", (1200, 189), (27, 44, 63))
    if timer == "gold":
        for x in (908, 945):
            base.paste((241, 180, 72), (x, 0, x + 14, 54))
    elif timer:
        base.paste((210, 210, 210), (952, 3, 969, 56))
        for x in (1002, 1028, 1054):
            base.paste((248, 183, 66), (x, 18, x + 13, 52))
    for i, label in enumerate(("skip", *reversed(actions))):
        if i == 0 and not skip:
            continue
        x = 815 - i * 170 + (0 if i else skip_offset)
        for y in range(20, 55):
            left = x - 68 + (y - 20) // 3
            base.paste(COLORS[label], (left, y, left + 126, y + 1))
        if ink and narrow:
            base.paste((23, 24, 27), (x - 12, 1, x + 14, 34))
            for delta in (-8, 3):
                base.paste((220, 211, 185), (x + delta, 5, x + delta + 6, 27))
        elif ink:
            for delta in (-33, -12, 9, 30):
                left = x + delta
                base.paste((29, 21, 18), (left - 3, 3, left + 13, 38))
                base.paste((219, 208, 182), (left, 6, left + 10, 34))
    return base


@pytest.mark.parametrize(
    "actions", [["riichi"], ["chi"], ["pon"], ["win"], ["chi", "pon"], ["pon", "win"]]
)
@pytest.mark.parametrize("width", [720, 1440])
def test_active_controls_keep_order_and_win_priority_evidence(actions, width):
    strip = _strip(*actions)
    for bars in (0, 82):
        board = Image.new("RGB", (1200 + 2 * bars, 189), (40, 40, 42))
        board.paste(strip, (bars, 0))
        compressed = BytesIO()
        size = (width, round(board.height * width / board.width))
        board.resize(size).save(compressed, format="JPEG", quality=94)
        with Image.open(compressed) as decoded:
            assert prompts.read_prompts(decoded) == actions


@pytest.mark.parametrize("actions", [["chi"], ["pon"], ["riichi"], ["pon", "win"]])
@pytest.mark.parametrize("shift", [(-32, -8, -13), (0, 0, 0), (31, 8, 13)])
def test_narrow_glyphs_single_gold_clock_and_displaced_skip(actions, shift):
    dx, dy, skip_offset = shift
    strip = _strip(*actions, timer="gold", narrow=True, skip_offset=skip_offset)
    board = Image.new("RGB", (1364, 189), (40, 40, 42))
    board.paste(strip, (82 + dx, dy))
    for width in (720, 1440):
        compressed = BytesIO()
        board.resize((width, round(189 * width / board.width))).save(
            compressed, format="JPEG", quality=94
        )
        with Image.open(compressed) as decoded:
            assert prompts.read_prompts(decoded) == actions


def test_gold_badge_bonus_without_main_time_and_missing_skip_are_insufficient():
    assert prompts.read_prompts(_strip("chi", timer="gold", skip=False)) == []
    assert prompts.read_prompts(_strip("pon", timer="gold", ink=False)) == []
    empty = _strip("chi", timer=False)
    empty.paste((245, 179, 69), (920, 2, 957, 50))
    assert prompts.read_prompts(empty) == []
    bonus = _strip("pon")
    bonus.paste((27, 44, 63), (951, 0, 980, 60))
    assert prompts.read_prompts(bonus) == []


@pytest.mark.parametrize("missing", ["timer", "ink", "skip"])
def test_coloured_plate_is_insufficient(missing):
    assert prompts.read_prompts(_strip("riichi", **{missing: False})) == []


def test_no_unknown_duplicate_or_contradictory_actions():
    for sequence in [(), ("unknown",), ("pon", "pon"), ("chi", "riichi")]:
        assert prompts.read_prompts(_strip(*sequence)) == []
    assert prompts.read_prompts(_strip("riichi", "win")) == ["win"]
    image = _strip("chi")
    image.paste(COLORS["chi"], (600, 56, 710, 79))
    assert prompts.read_prompts(image) == []
    for size in ((1440, 810), (1200, 98), (320, 50)):
        assert prompts.read_prompts(_strip("pon").resize(size)) == []


def _plane(seat, *, arrow=True, edges=2, tile=True):
    # A single upright face in column 3 of the second row. Work in the
    # camera's orientation for the vertical arrow and side illumination.
    plane = np.zeros((221, 288, 3), dtype=np.uint8)
    x0, y0 = rivers._ANCHORS[seat]
    x, y = x0 + 64, y0 + 42
    if tile:
        plane[y : y + 40, x : x + 30] = 222
    aligned = np.rot90(plane, seat)
    marker = np.zeros(plane.shape[:2], dtype=bool)
    marker[y + 20, x + 15] = True
    cy, cx = (int(axis[0]) for axis in np.where(np.rot90(marker, seat)))
    half = 15 if seat == 2 else 20
    green = (182, 245, 159)
    if arrow:
        for i in range(12):
            radius = 7 - i // 2
            aligned[cy - 42 + i, cx - radius : cx + radius] = green
    if edges >= 1:
        aligned[cy - 3 : cy + 31, cx - half - 10 : cx - half - 4] = green
    if edges >= 2:
        aligned[cy - 3 : cy + 31, cx + half + 4 : cx + half + 10] = green
    return Image.fromarray(plane)


@pytest.fixture
def planes(monkeypatch):
    # Bypass only perspective/scoreboard localization. Use the real rim
    # search, symbol matching and confidence gates on the synthetic views.
    refs = np.zeros((1, len(faces.LABELS), 451), dtype=np.float32)
    refs[0, faces.LABELS.index("P"), -1] = 1.0
    monkeypatch.setattr(faces, "references", lambda: refs)
    views = [Image.new("RGB", (288, 221)) for _ in range(4)]
    monkeypatch.setattr(rivers, "locate_scoreboard", lambda _: (720, 316, 1))
    monkeypatch.setattr(rivers, "_views", lambda *_: iter(views))
    mask = Image.new("RGB", (1440, 810))
    mask.paste((182, 245, 159), (450, 250, 490, 280))
    return mask, views


@pytest.mark.parametrize("seat", [1, 2, 3])
@pytest.mark.parametrize("arrow", [True, False])
def test_independent_highlight_and_same_seat_last_discard_must_agree(planes, seat, arrow):
    mask, views = planes
    views[seat] = _plane(seat, arrow=arrow)
    seen = [[], [], [], []]
    seen[seat] = ["N", "P"]
    target = {"seat": seat, "tile": "P"}
    result = (target, None) if arrow else (None, target)
    assert prompts.read_offer_evidence(mask, seen) == result
    assert prompts.read_offer(mask, seen) == result[0]
    assert prompts.read_glow(mask, seen) == result[1]
    # An older copy or the same tile at a different seat is insufficient.
    seen[seat] = ["P", "N"]
    seen[seat % 3 + 1] = ["P"]
    assert prompts.read_offer_evidence(mask, seen) == (None, None)
    seen[seat] = []
    assert prompts.read_offer_evidence(mask, seen) == (None, None)


@pytest.mark.parametrize("options", [{"arrow": False}, {"edges": 1}, {"edges": 0}, {"tile": False}])
def test_arrow_halo_and_visible_symbol_are_all_required(planes, options):
    mask, views = planes
    views[3] = _plane(3, **options)
    assert prompts.read_offer(mask, [[], [], [], ["P"]]) is None


def test_incomplete_or_conflicting_glows_cannot_supply_a_target(planes):
    mask, views = planes
    seen = [[], ["P"], [], ["P"]]
    views[3] = _plane(3, arrow=False, edges=1)
    assert prompts.read_offer_evidence(mask, seen) == (None, None)
    views[3] = _plane(3, arrow=False)
    views[1] = _plane(1)
    assert prompts.read_offer_evidence(mask, seen) == (None, None)
    views[1] = _plane(1, arrow=False)
    assert prompts.read_offer_evidence(mask, seen) == (None, None)


def test_diffuse_or_broken_light_does_not_count_as_a_narrow_edge():
    broad = np.ones((37, 18), dtype=bool)
    assert not prompts._narrow_edge(broad)
    dim = np.zeros_like(broad)
    dim[:, 5:10] = True
    assert prompts._narrow_edge(dim)
    dim[16:18] = False
    assert not prompts._narrow_edge(dim)


def test_multiple_targets_missing_refs_and_wrong_geometry_abstain(planes, monkeypatch):
    mask, views = planes
    seen = [[], ["P"], [], ["P"]]
    views[1] = _plane(1)
    views[3] = _plane(3)
    assert prompts.read_offer(mask, seen) is None
    assert prompts.read_offer(mask.resize((720, 405)), seen) is None
    assert prompts.read_offer(mask, []) is None
    views[1] = Image.new("RGB", (288, 221))
    assert prompts.read_offer(Image.new("RGB", (1440, 810)), seen) is None
    monkeypatch.setattr(faces, "references", lambda: None)
    assert prompts.read_offer(mask, seen) is None

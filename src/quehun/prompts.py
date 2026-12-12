"""Visual evidence of action buttons and an explicitly highlighted discard.

The hand strip and the masked public table are separate observations. Neither
one alone establishes that a call is legal or that its window is still open.
"""

import numpy as np
from PIL import Image

from . import faces
from . import rivers as river_reader


def _countdown(row):
    # Single gold time and the white-main/gold-bonus controls use different
    # positions. Require tall strokes, not a uniformly orange rectangle.
    timer = row[:68, 870:1110]
    r, g, b = timer.transpose(2, 0, 1)
    gold = (r > 188) & (g > 116) & (b < 179) & (r > b + 69) & (g > b + 26)
    single = gold[:, :163]
    if (
        225 <= single.sum() <= 2600
        and (single.sum(1) >= 3).sum() >= 32
        and single[:19].sum() >= 30
        and single[34:].sum() >= 47
    ):
        y, x = np.nonzero(single)
        if 9 <= np.ptp(x) <= 108 and single.sum() < 0.85 * (int(np.ptp(y)) + 1) * (int(np.ptp(x)) + 1):
            return True
    # A short gold bonus time alone is not a standalone clock.
    bonus = gold[10:66, 102:]
    if not 225 <= bonus.sum() <= 2200 or (bonus.sum(0) >= 3).sum() < 28:
        return False
    white = (timer.min(2) > 157) & (np.ptp(timer, axis=2) < 53)
    for x in (60, 40, 80):
        main = white[:62, x : x + 69]
        if 240 <= main.sum() <= 2200 and (main.sum(1) >= 3).sum() >= 30:
            return True
    return False


def _colors(patch):
    r, g, b = patch.transpose(2, 0, 1)
    return {
        "win": (r > g + 47) & (abs(g - b) < 19) & (r > 78) & (b < 100),
        "riichi": (r > g + 42) & (g > b + 20) & (r > 100),
        "chi": (g > r + 24) & (g > b + 9) & (b > r + 6) & (g > 60),
        "pon": (b > g + 13) & (g > r + 37) & (b > 76),
    }


def _anchor(row):
    # The bottom edge of the button next to Skip is largely free of text.
    # Find its baseline and horizontal centre instead of assuming fixed
    # positions for each language. The slanted foot extends ~7px right.
    for mask in _colors(row[:75, 500:800]).values():
        active = np.flatnonzero(mask[35:67, 110:184].mean(1) > 0.52)
        if len(active) < 4:
            continue
        bottom = int(active[-1]) + 36
        if not 42 <= bottom <= 65:
            continue
        for start, end in faces._runs(mask[bottom - 7 : bottom].mean(0) > 0.41):
            center = (start + end) // 2 + 493
            if 100 <= end - start <= 153 and 600 <= center <= 690:
                return center, bottom - 54
    return None


def _button(row, center, dy, skip=False):
    # Small Chinese glyphs still have several light strokes with a dark rim.
    # Require a coloured base, slanted corner and a visible lower boundary.
    patch = row[:, center - 76 : center + 76]
    letters = patch[max(0, 2 + dy) : 41 + dy, 25:127]
    light = (letters.max(2) > 166) & (letters.min(2) > 80)
    dark = (letters.max(2) < 121) & (letters.min(2) < 58)
    if not 110 <= light.sum() <= 2200 or dark.sum() < 170:
        return None
    strokes = np.flatnonzero(light.sum(0) >= 3)
    if (light.sum(1) >= 3).sum() < 9 or len(strokes) < 8 or np.ptp(strokes) < 14:
        return None
    if skip:
        r = patch[:, :, 0]
        grey = (np.ptp(patch, axis=2) < 26) & (r < 124) & (r > 27)
        if (
            grey[43 + dy : 54 + dy, 35:129].mean() > 0.76
            and grey[22 + dy : 53 + dy, 28:131].mean() > 0.51
        ):
            return "skip"
        return None
    for label, mask in _colors(patch).items():
        if (
            mask[43 + dy : 54 + dy, 35:129].mean() > 0.65
            and mask[22 + dy : 53 + dy, 28:131].mean() > 0.39
            and mask[43 + dy : 54 + dy, 125:138].mean() > 0.40
            and mask[max(0, dy + 1) : max(6, dy + 10), 137:149].mean() < 0.30
            and mask[63 + dy : 73 + dy, 39:124].mean() < 0.35
        ):
            return label
    return None


def read_prompts(image: Image.Image) -> list[str]:
    """Read active buttons left to right from a 72–100% hand strip.

    If present, 'win' takes precedence over other actions. A timer, a grey
    Skip control and at least one coloured action must agree on the layout.
    """
    # A 1200px 16:9 board has a 189px strip. Centre it within side bars.
    width, height = image.size
    if width < 640 or not 0.125 <= height / width <= 0.162:
        return []
    board = min(width, round(height * 1200 / 189))
    left = round((width - board) / 2)
    region = image.crop((left, 0, left + board, round(height * 86 / 189)))
    row = np.asarray(region.convert("RGB").resize((1200, 86), Image.Resampling.BILINEAR), dtype=np.int16)
    if not _countdown(row):
        return []
    anchor = _anchor(row)
    if not anchor:
        return []
    center, dy = anchor
    if not any(_button(row, center + spacing, dy, True) for spacing in (170, 155, 185)):
        return []
    actions = []
    for x in (center, center - 170, center - 340):
        action = _button(row, x, dy)
        if action is None:
            break
        actions.append(action)
    if len(set(actions)) != len(actions) or ("riichi" in actions and len(actions) > 1):
        return ["win"] if "win" in actions else []
    return actions[::-1]


def _glow(pixels):
    # Pale green or yellow-green. Exclude neutral paper and orange turn lamps.
    r, g, b = pixels.astype(np.int16).transpose(2, 0, 1)
    return (g > 191) & (r > 125) & (g > b + 25) & (g > r - 13)


def _arrow(area):
    if not 48 <= area.sum() <= 225:
        return False
    ay, ax = np.nonzero(area)
    return (
        abs(np.median(ax) - 16) <= 9
        and 8 <= np.median(ay) <= 23
        and 6 <= (area.sum(0) >= 3).sum() <= 22
        and 6 <= (area.sum(1) >= 3).sum() <= 23
    )


def _narrow_edge(edge):
    # Without a clear arrow, reject diffuse lighting, broad streaks and
    # scattered points. Two continuous lines must border this exact face.
    thickness = edge.sum(axis=1)
    return (
        edge[:, :2].mean() < 0.34
        and edge[:, -2:].mean() < 0.34
        and (edge.sum(axis=0) >= len(edge) * 0.70).sum() >= 2
        and any(end - start >= 25 for start, end in faces._runs((thickness >= 2) & (thickness <= 11)))
    )


def _highlight(mask, slot):
    # The rectified river is in player orientation. Map its candidate centre
    # back to the viewer's orientation where the arrow always points down.
    x, y = slot.x + slot.width // 2, slot.y + slot.height // 2
    if slot.seat == 1:
        x, y = y, mask.shape[1] - 1 - x
    elif slot.seat == 2:
        x, y = mask.shape[1] - 1 - x, mask.shape[0] - 1 - y
    elif slot.seat == 3:
        x, y = mask.shape[0] - 1 - y, x
    else:
        return None
    aligned = np.rot90(mask, slot.seat)
    half = (slot.width if slot.seat == 2 else slot.height) // 2
    if not 19 <= y <= len(aligned) - 32 or not half + 16 <= x <= aligned.shape[1] - half - 16:
        return None
    arrow = aligned[max(0, y - 51) : y - 18, x - 16 : x + 17]
    # The tile face can hide part of the halo. Require two separate edges
    # around this tile as well as the compact marker above it.
    # Include a sliver of the paper so the inner boundary is measurable
    # even when rounding puts the illuminated rim on the nominal edge.
    left = aligned[y - 5 : y + 32, x - half - 16 : x - half + 2]
    right = aligned[y - 5 : y + 32, x + half - 2 : x + half + 16]
    edges = [left, right]
    if y + 51 <= len(aligned):
        edges.append(aligned[y + 28 : y + 51, x - half : x + half].T)
    if sum(int((edge.sum(1) >= 2).sum() >= 20) for edge in edges) < 2:
        return None
    if y >= 51 and _arrow(arrow):
        return "offer"
    # A missing or clipped arrow can never authorize a call. A conflicting
    # visible marker is a reason to reject even the supplementary evidence.
    if slot.rim >= 2.42 and arrow.sum() < 48 and sum(_narrow_edge(edge) for edge in edges) >= 2:
        return "glow"
    return None


def read_offer_evidence(image: Image.Image, rivers: list[list[str]]) -> tuple[dict | None, dict | None]:
    """Return (arrow-confirmed offer, halo-only hint), never both, in one pass."""
    missing = (None, None)
    if image.size != (1440, 810) or len(rivers) != 4 or not any(rivers[1:]):
        return missing
    refs = faces.references()
    if refs is None:
        return missing
    if image.mode != "RGB":
        image = image.convert("RGB")
    # Most frames have no marker. Avoid a second perspective transform then.
    opponent_area = image.crop((360, 90, 1080, 456))
    if _glow(np.asarray(opponent_area)[::2, ::2]).sum() < 60:
        return missing
    center = river_reader.locate_scoreboard(image)
    if center is None:
        return missing
    views = list(river_reader._views(image, center))
    candidates = []
    for seat in (1, 2, 3):
        mask = _glow(np.asarray(views[seat]))
        if mask.sum() < 160:
            continue
        rim = river_reader._rims(views[seat])
        for slot in river_reader._locations(rim, seat, False):
            if slot.rim >= 2.35 and (kind := _highlight(mask, slot)):
                candidates.append((slot, kind))
    if len(candidates) != 1:
        return missing
    # Recheck only the marked cell. A compressed river list has lost its
    # gaps, so indexing it with the physical column could name another tile.
    slot, kind = candidates[0]
    if not rivers[slot.seat]:
        return missing
    matches = river_reader._match(views, [slot], refs)
    quality, margin = (0.90, 0.05) if kind == "offer" else (0.92, 0.06)
    if matches[0].quality < quality or matches[0].margin < margin:
        return missing
    rows, _ = river_reader._select(matches)
    label = rows[slot.seat][slot.index]
    # The independently identified face must agree with the last verified
    # discard on that same side. Never fill an unread face from the list.
    if not label or label != rivers[slot.seat][-1]:
        return missing
    tile = {"seat": slot.seat, "tile": label}
    return (tile, None) if kind == "offer" else (None, tile)


def read_offer(image: Image.Image, rivers: list[list[str]]) -> dict | None:
    """Confirm one marked opponent tile, independently of the last recognized index."""
    return read_offer_evidence(image, rivers)[0]


def read_glow(image: Image.Image, rivers: list[list[str]]) -> dict | None:
    """Return only a halo-only clue. Do not use it as a confirmed offer."""
    return read_offer_evidence(image, rivers)[1]

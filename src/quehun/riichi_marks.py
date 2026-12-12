"""Positive visual evidence of riichi on the center scoreboard alone.

No discard orientations, hand, player identities or table-wide stick count
are used. A false value means no reliable mark was seen for that seat.
"""

import numpy as np
from PIL import Image

# Radial distances from the cyan display, normalized to a 1440 x 810 board.
# Each pair covers the gold score and then the narrow outer stick recess.
# The orange turn lamp lies in the gap between those two regions.
_DISTANCES = (
    (35, 55, 70, 81),  # self
    (52, 77, 98, 113),  # right
    (34, 52, 63, 78),  # opposite
    (52, 77, 98, 113),  # left
)


def _text_centers(panel):
    """Find two lines of cyan text amid table decoration and replay effects."""
    mid = panel.shape[1] // 2
    r, g, b = panel[:, mid - 70 : mid + 70].transpose(2, 0, 1)
    cyan = (b - r > 38) & (g - r > 33) & (g > 89) & (b > 95) & (r < 108)
    mass = cyan.sum(axis=1)
    edges = np.flatnonzero(np.diff(np.pad((mass > 3) & (mass < 68), 1)))
    lines = [(a, b) for a, b in edges.reshape(-1, 2) if 6 <= b - a <= 24]
    for (a, b), (c, d) in zip(lines, lines[1:], strict=False):
        if not 4 <= c - b <= 21 or not 29 <= d - a <= 51:
            continue
        cols = np.flatnonzero(cyan[a:d].sum(axis=0) >= 2)
        if len(cols) < 22 or not 36 <= np.ptp(cols) <= 69:
            continue
        x = mid - 70 + round((int(cols[0]) + int(cols[-1])) / 2)
        scale = ((np.ptp(cols) + 1) / 57 + (d - a) / 43) / 2
        yield x, round((int(a) + int(d) - 1) / 2), scale


def _score_centroid(band, low, high, scale):
    start = round(low * scale)
    region = band[start : round(high * scale)]
    r, g, b = region.transpose(2, 0, 1)
    points = np.nonzero((r - g > 10) & (g - b > 18) & (r > 120) & (g > 90))[0]
    if len(points) < 24 * scale**2 or (region.max(axis=2) < 110).mean() < 0.40:
        return None
    return start + float(points.mean())


def locate_scoreboard(image: Image.Image) -> tuple[float, float, float] | None:
    """Return (center_x, center_y, scale) in the supplied image's pixels.

    Anchor for a 1440 x 810 board is (720, 315, 1). Margins can move this
    anchor. Estimate board scale from the opposing pairs of score displays.
    """
    w, h = image.size
    if w < 640 or h < 1 or not 1.40 <= w / h <= 2.3:
        return None
    unit = w / 1440
    left, top = round(w * 0.39), round(h * 0.2)
    bottom = round(h * 0.60)
    size = round((w - 2 * left) / unit), round((bottom - top) / unit)
    area = image.crop((left, top, w - left, bottom)).convert("RGB")
    panel = np.asarray(area.resize(size, Image.Resampling.BILINEAR), dtype=np.int16)
    for x, y, rough in _text_centers(panel):
        if not 0.70 < rough < 1.16 or min(y, size[1] - y) < 64:
            continue
        distances = [
            _score_centroid(band, low, high, rough)
            for band, (low, high, _, _) in zip(_bands(panel, x, y), _DISTANCES, strict=True)
        ]
        if None in distances:
            continue
        down, right, up, west = distances
        sx, sy = (right + west) / 126, (down + up) / 86
        if abs(sx - sy) > 0.06 or abs(rough - sx) > 0.12:
            continue
        factor = (sx + sy) / 2
        # Score digit widths and JPEG chroma blur can shift the centroids
        # by a pixel or two. Prefer the fitted board size when they agree.
        fitted = min(1.0, 16 * h / (9 * w))
        if abs(factor - fitted) < 0.032:
            factor = fitted
        cx = x + (right - west) / 2 - 0.6 * factor
        cy = y + (down - up) / 2 - factor
        return left + cx * unit, top + cy * unit, factor * unit
    return None


def _bands(panel, x, y):
    # Each view points outwards, with its first axis measuring distance.
    return (
        panel[y : y + 90, x - 32 : x + 32],
        panel[y - 26 : y + 26, x : x + 125].swapaxes(0, 1),
        panel[max(0, y - 90) : y, x - 32 : x + 32][::-1],
        panel[y - 26 : y + 26, max(0, x - 125) : x][:, ::-1].swapaxes(0, 1),
    )


def _has_score(region):
    r, g, b = region.transpose(2, 0, 1)
    digits = (r - g > 10) & (g - b > 18) & (r > 120) & (g > 90)
    return digits.sum() >= 28 and (region.max(axis=2) < 110).mean() > 0.40


def _marked(band, start, stop):
    """Require a mark across the recess with a darker edge on the far side."""
    slot = band[start:stop]
    r, g, b = slot.transpose(2, 0, 1)
    bright = (slot.max(axis=2) > 160) & (r + g + b > 345)
    # Avoid mistaking light felt, cropped edges or an animated hand for a
    # stick. Perspective compresses the two horizontal recesses more.
    side = band.shape[1] == 52
    span = (bright.sum(axis=0) >= 2).sum()
    if span < (23 if side else 34) or bright.sum() < (190 if side else 110):
        return False
    if bright[len(bright) // 2 :].sum() < 60:
        return False
    beyond = band[stop : stop + 7].max(axis=2) > 160
    if beyond.mean(axis=1).min() > 0.48:
        return False
    # A uniform orange light is never enough. The gold-bar cosmetic has
    # a bright, wide body with high-contrast lettering across its middle.
    orange = (r >= g - 5) & (g > b + 32) & (g > 110) & (b < 160)
    if orange[bright].mean() > 0.70:
        lettering = (g < 165) & bright
        return bool(
            bright.mean() > 0.68 and (g > 210).mean() > 0.26 and lettering[3:-3, 16:-16].mean() > 0.05
        )
    return True


def read_riichi_marks(image: Image.Image) -> list[bool]:
    """Return visible marks in self, right, opposite, left order."""
    missing = [False] * 4
    center = locate_scoreboard(image)
    if center is None:
        return missing
    x, y, scale = center
    bounds = (
        round(x - 135 * scale),
        round(y - 102 * scale),
        round(x + 135 * scale),
        round(y + 102 * scale),
    )
    area = image.crop(bounds).convert("RGB").resize((270, 204), Image.Resampling.BILINEAR)
    bands = _bands(np.asarray(area, dtype=np.int16), 135, 102)
    marks = []
    for band, (near, far, start, stop) in zip(bands, _DISTANCES, strict=True):
        if not _has_score(band[near:far]):
            return missing
        marks.append(_marked(band, start, stop))
    return marks

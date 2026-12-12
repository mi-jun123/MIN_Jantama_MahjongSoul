"""Read the player's seat and round winds from the masked scoreboard only."""

import numpy as np
from PIL import Image

from .riichi_marks import locate_scoreboard

# Centers of the wind badges in a normalized 290 x 220 scoreboard crop.
# Starting with self and going around the board to the right, the player
# sits E, N, W, S respectively when that corner is marked as dealer.
_BADGES = ((42, 180), (248, 180), (240, 44), (50, 44))


def _seat(panel: np.ndarray) -> str | None:
    dealer = []
    for i, (x, y) in enumerate(_BADGES):
        badge = panel[y - 10 : y + 10, x - 15 : x + 15]
        r, g, b = badge.transpose(2, 0, 1)
        red = ((r > 75) & (r > g + 38) & (r > b + 23)).mean()
        dark = ((r < 66) & (g < 54) & (b < 54)).mean()
        navy = ((b > r + 13) & (b > g + 10) & (b < 130) & (r < 100)).mean()
        pale = ((badge.min(axis=2) > 96) & (np.ptp(badge, axis=2) < 65)).mean()
        if 0.25 <= red <= 0.90 and 0.07 <= dark <= 0.66 and navy < 0.08 and pale < 0.07:
            dealer.append(i)
        elif not (red < 0.07 and dark < 0.55 and navy >= 0.15 and 0.08 <= pale <= 0.70):
            # A missing fourth player, a covered badge or an unsupported skin.
            return None
    return "ENWS"[dealer[0]] if len(dealer) == 1 else None


def _round(panel: np.ndarray) -> str | None:
    """Recognize the strokes of 東 or 南 in the cyan '<wind><digit>局' row."""
    r, g, b = panel[82:109, 108:182].transpose(2, 0, 1)
    # Chroma locates the text, luminance separates its strokes despite JPEG
    # chroma subsampling. Trim the whole line before comparing character parts.
    strokes = np.clip((g - 60) / 68, 0, 1) * np.clip((np.minimum(g, b) - r - 8) / 26, 0, 1)
    mask = strokes > 0.22
    rows = np.flatnonzero(mask.sum(axis=1) > 6)
    cols = np.flatnonzero(mask.sum(axis=0) >= 3)
    if not len(rows) or not len(cols) or not (15 <= np.ptp(rows) <= 21 and 53 <= np.ptp(cols) <= 62):
        return None
    line = strokes[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    image = Image.fromarray(line.astype(np.float32))
    wind, number, suffix = np.hsplit(np.asarray(image.resize((60, 18), Image.Resampling.BILINEAR)), 3)
    # Expect the cap and right leg of 局 with an open lower left, plus a
    # narrow numeral. In particular, the English 'East 1' has no such suffix.
    if not (
        suffix[2:7, 2:15].mean() > 0.68
        and suffix[11:16, 13:17].mean() > 0.50
        and suffix[14:, 2:6].mean() < 0.13
        and 0.11 < number.mean() < 0.50
        and wind[1:11, 6:10].mean() > 0.78
        and wind[2:4, 3:15].mean() > 0.80
    ):
        return None

    # 東 has a central stem through the bottom and no long side walls.
    # 南 has two long walls, a gap beneath the top bar on the right,
    # and no horizontal bar closing the bottom (as in 西).
    upper_right = wind[4:6, 12:16].mean()
    left = wind[10:15, :3].mean()
    right = wind[8:16, 15:18].mean()
    if upper_right > 0.90 and left < 0.58 and right < 0.77 and wind[13:, 7:10].mean() > 0.65:
        return "E"
    if (
        upper_right < 0.80
        and left > 0.59
        and right > 0.73
        and wind[15:, 14:17].mean() > 0.60
        and wind[16:, 4:7].mean() < 0.30
        and wind[16:, 10:13].mean() < 0.45
    ):
        return "S"
    return None


def read_winds(image: Image.Image) -> dict[str, str]:
    """Return only supported, visible winds. A partial result is intentional."""
    center = locate_scoreboard(image)
    if center is None:
        return {}
    x, y, scale = center
    bounds = (
        round(x - 145 * scale),
        round(y - 110 * scale),
        round(x + 145 * scale),
        round(y + 110 * scale),
    )
    crop = image.crop(bounds).convert("RGB").resize((290, 220), Image.Resampling.BILINEAR)
    panel = np.asarray(crop, dtype=np.int16)
    seat = _seat(panel)
    if seat is None:
        return {}
    result = {"seat_wind": seat}
    round_wind = _round(panel)
    if round_wind is not None:
        result["round_wind"] = round_wind
    return result

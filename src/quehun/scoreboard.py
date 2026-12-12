"""Read only the central display of a masked four-player table.

All readings are optional. A score is useful only alongside the other three,
so rejecting even a single digit drops the whole vector. There is no history,
inference from the dealer, or filling in missing points by subtraction.
"""

import numpy as np
from PIL import Image

from .riichi_marks import locate_scoreboard
from .winds import _seat


def _unit(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=-1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 0.001)


def _templates(*rows: str) -> np.ndarray:
    pixels = np.array([list(row.replace(" ", "").replace(".", "0")) for row in rows], dtype=np.float32)
    cells = pixels.reshape(10, -1, 8).transpose(1, 0, 2)
    return _unit(cells.reshape(len(cells), 80)).T


# Quantized mean stroke strength, 8 x 10 per digit. The gold points, cyan
# draw count and slanted round number have different typefaces and spacing.
# Columns run 0..9 (1..4 for the round). See scripts/bench_scoreboard.py for
# the public calibration set. No screenshots or external OCR are needed.
_SCORES = _templates(
    ".146531. .12431.. .246531. .256531. ...1331. 1466652. .135531. 3445542. 1356641. .25652..",
    "1588883. 246861.. 2687883. 26878841 ..14872. 2798773. 14667741 46778951 37757841 3677773.",
    "37623762 367972.1 37523861 37413861 .137973. 374211.. 36422431 11125741 47413762 57313751",
    "583.1584 123762.1 241.2761 12113852 .3557731 37644211 57543311 ...15631 37524752 672.1673",
    "783.1485 ..2762.1 ...25741 ..148831 25425731 38767742 69877742 ...36511 37878841 57424884",
    "683.1485 ..2662.1 ..36741. ...36852 56325731 13212773 68523664 ..1463.1 47646862 26777984",
    "573.1573 ..2661.1 136631.1 22..2784 77668963 11..1574 563.1564 ..2641.1 673.2673 12334652",
    "37523662 ..2661.1 2784211. 46313773 44457852 35313662 36412553 .1463... 57313673 24313641",
    "1477763. ..1551.. 48866531 26767741 ...1452. 2676763. 14666631 .2541... 36767741 2576752.",
    ".13552.. ...22... 1333332. .246531. ....111. .14542.. .13542.. ..11.... .245421. .13531..",
)

_REMAINING = _templates(
    "..1231.. ....1... ..23431. ..1342.. .....1.. ..1111.. ..13431. ..1111.. ..1342.. ..2442..",
    ".168973. ..1561.. .2788851 .169995. ....362. .267774. .158995. .2666662 .279984. .289983.",
    ".4965871 .27992.. .6954782 .5953792 ...3894. .597664. .4964771 .3777893 .6943881 17843781",
    "1771.492 .26782.. 1651.493 .351.493 ..16894. .67221.. .683243. ..111681 1771.592 185..492",
    "185..284 ..1372.. .21.1582 ....2671 .155483. .685552. 1786773. ....174. .4843761 1761.494",
    "174..174 ...261.. ...1364. ...1575. .351273. .5633651 17843661 ....361. .276575. .3743684",
    "164..163 ...261.. ..14431. ....1362 1542374. .11..372 1661.273 ....54.. .4411362 ..343472",
    ".45..261 ...261.. .1552... .23..263 25435751 .11..262 .451.273 ...152.. 163..263 .121.261",
    ".253144. ...151.. .364221. .3621451 .111363. .2422451 .2532451 ...34... 15511362 .252243.",
    "..34431. ...12... .243321. .145552. ....131. .134431. ..34442. ...21... .2444431 .134431.",
)

_KYOKU = _templates(
    "...143.. ..25652. ...24651 ...32.1.",
    "..16982. .1787961 ..489993 ..286472",
    "..16982. .1533871 ..365893 ..596692",
    "...3881. ...1694. ...16961 .1784871",
    "...396.. ...4851. ...5895. .3854851",
    "...484.. ..2861.. ...34571 16867962",
    "...672.. .1672... ....1582 14568751",
    "..1761.. .385111. ..125861 ..14731.",
    "..274... .587663. .267851. ...451..",
    "..142... .233541. .15531.. ...23...",
)

# Normalized cell width, height and expected center of each rotated strip
# in the order self, right, opposite, left. The side scores are foreshortened.
_LAYOUT = (
    (11.9, 15, 39.5, 11.25),
    (8.1, 21, 31.5, 19.0),
    (11.35, 13.5, 42.0, 10.0),
    (8.1, 21, 33.0, 17.5),
)


def _bounds(strokes: np.ndarray) -> tuple[float, float, int, int] | None:
    mask = strokes > 0.29
    rows = np.flatnonzero(mask.sum(axis=1) >= 2)
    cols = np.flatnonzero(mask.sum(axis=0) >= 2)
    if not len(cols) or not len(rows):
        return None
    width, height = int(np.ptp(cols)) + 1, int(np.ptp(rows)) + 1
    return float(cols[0]) + width / 2, float(rows[0]) + height / 2, width, height


def _read(
    strokes: np.ndarray,
    templates: np.ndarray,
    count: int,
    center: tuple[float, float],
    cell: tuple[float, float],
    min_score: float,
    min_margin: float,
) -> str | None:
    width, height = cell
    x = center[0] - count * width / 2
    y = center[1] - height / 2
    # Gold numbers are only eight pixels wide on the sides. Adjust the
    # registration of the entire strip together, never individual digits.
    offsets = (-0.65, 0.0, 0.65) if templates is _SCORES else (0.0,)
    image = Image.fromarray(strokes)
    shifts = []
    for dx in offsets:
        box = (x + dx, y, x + dx + count * width, y + height)
        if box[0] < 0 or y < 0 or box[2] > image.width or box[3] > image.height:
            continue
        resized = image.resize((8 * count, 10), Image.Resampling.BILINEAR, box=box)
        shifts.append(np.asarray(resized).reshape(10, count, 8).transpose(1, 0, 2))
    if not shifts:
        return None
    cells = np.stack(shifts).reshape(-1, count, 80)
    similarities = _unit(cells) @ templates
    index = similarities.max(axis=2).mean(axis=1).argmax()
    scores = similarities[index]
    ranked = np.sort(scores, axis=1)
    if (cells[index].std(axis=1) < 0.080).any():
        return None
    if (ranked[:, -1] < min_score).any() or ((ranked[:, -1] - ranked[:, -2]) < min_margin).any():
        return None
    return "".join(map(str, scores.argmax(axis=1)))


def _points(strip: np.ndarray, seat: int) -> int | None:
    red, _, blue = strip.transpose(2, 0, 1)
    ink = np.clip((red - 70) / 140, 0, 1) * np.clip((red - blue - 6) / 18, 0, 1)
    bounds = _bounds(ink)
    if bounds is None:
        return None
    cx, cy, width, height = bounds
    pitch, size, expected_x, expected_y = _LAYOUT[seat]
    count = round((width + 1) / pitch)
    if not (3 <= count <= 5 and abs(size - height) <= 4 and abs(count * pitch - width) <= 4):
        return None
    # The final zero has a predictable right margin even when the first
    # digit is narrow. Blend that edge with the measured center.
    margin = 0.5 if seat % 2 else 0.85
    cx += 0.4 * (width / 2 + margin - count * pitch / 2)
    if abs(cx - expected_x) > 2.5 or abs(cy - expected_y) > 2.6:
        return None
    digits = _read(ink, _SCORES, count, (cx, cy), (pitch, size), 0.69, 0.05)
    if digits and digits.endswith("00") and not digits.startswith("0"):
        return int(digits)
    return None


def _scores(panel: np.ndarray) -> list[int] | None:
    strips = (
        panel[144:165, 105:185],
        np.rot90(panel[78:139, 191:224], -1),
        np.rot90(panel[57:77, 105:185], 2),
        np.rot90(panel[78:139, 66:99]),
    )
    scores = []
    for seat, strip in enumerate(strips):
        points = _points(strip, seat)
        if points is None:
            return None
        scores.append(points)
    # Both 25k and 30k starts occur in the public fixtures. Each unpaid
    # riichi stick reduces the total by 1000. Never use this to repair a digit.
    total = sum(scores)
    if total % 1000 or not (94000 <= total <= 100000 or 114000 <= total <= 120000):
        return None
    return scores


def _center(panel: np.ndarray) -> dict[str, int]:
    red, green, blue = panel[83:136, 110:180].transpose(2, 0, 1)
    ink = np.clip((green - 60) / 75, 0, 1) * np.clip((np.minimum(green, blue) - red - 8) / 27, 0, 1)
    # Very small captures are enlarged before reaching us. Once the short
    # strokes merge, 2/1 and 8/6 can be confident but wrong matches. Require
    # sharp edges in the two lines, measured by the mean second difference.
    edge_strength = sum(np.abs(np.diff(ink, n=2, axis=axis)).mean() for axis in (0, 1))
    if edge_strength < 0.082:
        return {}
    upper, lower = ink[:25], ink[32:]
    top, bottom = _bounds(upper), _bounds(lower)
    if top is None or bottom is None:
        return {}
    x, y, width, height = top
    left = bottom[0] - bottom[2] / 2
    if not (53 <= width <= 62 and 15 <= height <= 22 and abs(x - 36) <= 3 and abs(y - 14) <= 3):
        return {}
    if not (4 <= left <= 16 and 42 <= bottom[2] <= 60 and 12 <= bottom[3] <= 18):
        return {}
    result = {}
    # "East 1" / "× 31" and "東1局" / "余 31" share digit shapes in
    # the lower row. The prefix width locates the upper number.
    offset = 22.5 if left > 10 else -1.25
    numeral = _read(upper, _KYOKU, 1, (x + offset, y), (17.5, 18), 0.81, 0.08)
    if numeral is not None:
        result["kyoku"] = int(numeral) + 1
    remaining = _read(lower, _REMAINING, 2, (x + 10.2, bottom[1]), (17.6, 15), 0.75, 0.04)
    if remaining is not None and int(remaining) <= 70:
        result["remaining"] = int(remaining)
    return result


def read_scoreboard(image: Image.Image) -> dict:
    """Return visible scores in self/right/across/left order, remaining and kyoku."""
    center = locate_scoreboard(image)
    if center is None:
        return {}
    x, y, scale = center
    box = (
        round(x - 145 * scale),
        round(y - 110 * scale),
        round(x + 145 * scale),
        round(y + 110 * scale),
    )
    # Never read beyond the central public mask, even with a spurious anchor.
    if box[0] < image.width / 4 or box[2] > 3 * image.width / 4:
        return {}
    extra_top = box[0] >= image.width * 0.35 and box[2] <= image.width * 0.65
    top = round(image.height * (88 if extra_top else 146) / 810)
    if box[1] < top or box[3] > round(image.height * 664 / 810):
        return {}
    crop = image.crop(box).convert("RGB").resize((290, 220), Image.Resampling.BILINEAR)
    panel = np.asarray(crop, dtype=np.float32)
    if _seat(panel) is None:
        return {}
    result = _center(panel)
    scores = _scores(panel)
    if scores is not None:
        result["scores"] = scores
    return result

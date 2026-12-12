"""Read complete, unambiguous chii and pon from the existing bottom hand strip."""

from collections import Counter

import numpy as np
from PIL import Image

from . import faces


def _row(paper, width, groups):
    # A face on the table ends at a common horizontal ledge. The player's
    # upright hand has no such ledge and is usually on a different baseline.
    right = paper[:, round(width * 0.78) : round(width * 0.98)]
    votes = np.count_nonzero(right[:-1] & ~right[1:], axis=1)
    start = max(0, len(paper) - round(width * 0.084))
    stop = len(paper) - round(width * 0.008)
    y = start + int(votes[start:stop].argmax())
    if votes[y] < width * 0.035 or y < width * 0.04:
        return None
    band = paper[y - max(2, round(width * 0.002)) : y]
    spans = [
        (left, end)
        for left, end in faces._runs(band.mean(0) >= 0.5)
        if left >= width * 0.32 and end - left > width * 0.016
    ]
    if not spans or not width * 0.79 < spans[-1][1] < width * 0.98:
        return None
    # Inspect the entire connected row, never just the last three tiles of
    # a four-tile kan. An unrelated hand fragment farther left is harmless.
    first = len(spans) - 1
    while first and spans[first][0] - spans[first - 1][1] <= width * 0.009:
        first -= 1
    spans = spans[first:]
    if len(spans) != groups * 3:
        return None
    unit = float(np.median(sorted(end - left for left, end in spans)[: 2 * groups]))
    if not width * 0.023 <= unit <= width * 0.050 or y < unit * 1.65:
        return None
    horizontal = []
    for i, (left, end) in enumerate(spans):
        ratio = (end - left) / unit
        if not (0.9 <= ratio <= 1.1 or 1.22 <= ratio <= 1.48):
            return None
        if i and left - spans[i - 1][1] > 0.2 * unit:
            return None
        horizontal.append(ratio > 1.2)
    if any(sum(horizontal[i : i + 3]) != 1 for i in range(0, len(spans), 3)):
        return None
    return y, unit, spans, horizontal


def _rectify(image, paper, rgb, y, unit, spans, horizontal):
    # Estimate the camera centre from the right edge, even if the original
    # window has side bars or a cropped left edge.
    board_width = unit / 0.034
    centre = spans[-1][1] - 0.45 * board_width
    depth = np.arange(round(unit * 1.65))
    tiles = []
    for (left, right), sideways in zip(spans, horizontal, strict=True):
        width = right - left
        inset = round(width * 0.18)
        side = rgb[y + 1 : y + 2 + round(unit * 0.08), left + inset : right - inset]
        grey = (side.min(2) >= 150) & (side.max(2) <= 198) & (np.ptp(side, axis=2) < 28)
        # JPEG resampling can blend one edge row with the face or the back.
        if max(grey[1:].mean(), grey[:-1].mean()) < 0.78:
            return []
        x = (left + right) / 2
        slope = (x - centre) * 0.645 / board_width
        centres = np.rint(x - slope * depth).astype(int)
        columns = np.arange(inset, width - inset) - width // 2
        light = paper[(y - depth)[:, None], centres[:, None] + columns].mean(1)
        top = np.flatnonzero(light > 0.45)
        if not len(top):
            return []
        height = int(top[-1]) + 1
        # A second tile stacked above the called tile is an added kan. Reject
        # the whole read if a taller face or stray ink obscures its silhouette.
        lo, hi = (0.74, 0.97) if sideways else (1.02, 1.29)
        if not lo <= height / unit <= hi or light[height + 2 :].mean() > 0.15:
            return []
        w, h = (60, 40) if sideways else (40, 60)
        tile = image.transform(
            (w, h),
            Image.Transform.AFFINE,
            (width / w, slope * height / h, left - slope * (height - 2), 0, height / h, y + 1 - height),
            Image.Resampling.BILINEAR,
        )
        tiles.append(tile.transpose(Image.Transpose.ROTATE_270) if sideways else tile)
    return tiles


def _classify(tiles, horizontal, refs):
    # The profile images include different amounts of paper above the ink.
    # Test a small range of alignments but require one theme for every tile.
    batch = []
    for size, normal, rotated in (
        ((42, 68), (0, 10), (-1, 7)),
        ((42, 68), (0, 8), (-1, 5)),
        ((41, 62), (0, 3), (-2, -1)),
        ((42, 68), (0, 7), (-1, 4)),
    ):
        for tile, sideways in zip(tiles, horizontal, strict=True):
            padded = Image.new("RGB", size, (222, 222, 222))
            padded.paste(tile, rotated if sideways else normal)
            batch.append(padded)
    query = faces.features(batch).reshape(-1, len(tiles), refs.shape[-1])
    scores = np.einsum("abd,tcd->tabc", query, refs).max(axis=1)
    best = scores[scores.max(axis=2).mean(axis=1).argmax()]
    quality = best.max(axis=1)
    margin = quality - np.partition(best, -2, axis=1)[:, -2]
    if quality.min() < 0.89 or quality.mean() < 0.925 or margin.min() < 0.018:
        return []
    return [faces.LABELS[i] for i in best.argmax(axis=1)]


def _legal(labels, horizontal):
    bases = [label.removesuffix("r") for label in labels]
    if any(count > 4 for count in Counter(bases).values()):
        return False
    for suit in "mps":
        if labels.count(f"5{suit}r") > 1 or labels.count(f"5{suit}") > 3:
            return False
    for i in range(0, len(labels), 3):
        a, b, c = sorted(bases[i : i + 3])
        if a == b == c:
            continue
        if not horizontal[i] or len(a) != 2 or not a[-1] == b[-1] == c[-1]:
            return False
        if not int(a[0]) + 2 == int(b[0]) + 1 == int(c[0]):
            return False
    return True


def read_melds(image: Image.Image, hand_count: int) -> list[str]:
    """Return all self calls left to right, or [] on any doubt, including a kan.

    Each three-tile group contains the called tile once. Both before and
    after drawing, the concealed tile count must agree with the whole row.
    """
    if type(hand_count) is not int or hand_count not in (1, 2, 4, 5, 7, 8, 10, 11):
        return []
    width, height = image.size
    if width < 640 or height < width * 0.07:
        return []
    refs = faces.references()
    if refs is None:
        return []
    image = image.crop((0, max(0, height - round(width * 0.17)), width, height)).convert("RGB")
    rgb = np.asarray(image)
    red, green, blue = rgb.transpose(2, 0, 1)
    low = np.minimum(np.minimum(red, green), blue)
    high = np.maximum(np.maximum(red, green), blue)
    paper = (low > 188) & (high - low < 29)
    row = _row(paper, width, (14 - hand_count) // 3)
    if row is None:
        return []
    horizontal = row[-1]
    tiles = _rectify(image, paper, rgb, *row)
    if not tiles:
        return []
    labels = _classify(tiles, horizontal, refs)
    return labels if labels and _legal(labels, horizontal) else []

"""Read the exposed dora indicators, in order, from the top-left scoreboard.

The caller supplies a board-sized RGB image. Everything outside its first
20% in each dimension may be masked. The values are the printed tiles, not
their successors. A partial or ambiguous reading is deliberately discarded.
"""

from collections import Counter

import numpy as np
from PIL import Image

from . import faces

# Work in the coordinates of a 1440 x 810 game surface. The indicator tiles
# are upright and slightly wider than the player's upright hand tiles.
_WIDTH = 39
_HEIGHT = 56
_STEP = 42


def _border_scores(paper):
    """Score a full light rim with a dark separator just outside it."""
    integral = np.pad(paper.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def density(x, y, w, h):
        total = integral[y + h, x + w] + integral[y, x]
        total -= integral[y + h, x] + integral[y, x + w]
        return total / (w * h)

    def score(x, y):
        w, h = _WIDTH, _HEIGHT
        rim = (
            density(x, y + 3, 2, h - 6)
            + density(x + w - 2, y + 3, 2, h - 6)
            + density(x + 3, y, w - 6, 3)
            + density(x + 3, y + h - 3, w - 6, 3)
        )
        outside = (
            density(x - 2, y + 3, 2, h - 6)
            + density(x + w, y + 3, 2, h - 6)
            + density(x + 3, y - 2, w - 6, 2)
            + density(x + 3, y + h, w - 6, 2)
        )
        return rim - 0.7 * outside

    return score


def _visible_tiles(panel):
    pixels = np.asarray(panel)
    # Resampling and JPEG compression darken the one-pixel frame. Use a
    # more tolerant mask to localize it than to identify exposed paper.
    paper = (pixels.min(axis=2) > 143) & (np.ptp(pixels, axis=2) < 48)
    score = _border_scores(paper)
    # Restrict the anchor to slot one. Never slide over a missing indicator
    # to start a plausible-looking row at a later slot.
    xs, ys = np.arange(11, 38), np.arange(20, 60)
    anchors = score(xs[None, :], ys[:, None])
    iy, ix = np.unravel_index(anchors.argmax(), anchors.shape)
    if anchors[iy, ix] < 2.35:
        return []
    first, y = int(xs[ix]), int(ys[iy])
    offsets = first + _STEP * np.arange(5)[:, None] + np.arange(-3, 4)
    strengths = score(offsets, y)
    tiles = []
    covered = False
    for positions, scores in zip(offsets, strengths, strict=True):
        j = scores.argmax()
        x = int(positions[j])
        area = pixels[y : y + _HEIGHT, x : x + _WIDTH]
        # A decorated back can have a white emblem in the middle. Look for
        # neutral paper near the edges instead of counting the emblem.
        edge = area[[2, 3, -4, -3], 5:-5]
        white = (edge.min(axis=2) > 155) & (np.ptp(edge, axis=2) < 17)
        if white.mean() < 0.35:
            if np.ptp(edge, axis=2).mean() < 17:  # Uncolored occlusion or mask.
                return []
            covered = True
            continue
        if covered or scores[j] < 2.25 or white.mean() < 0.40:
            return []
        tiles.append(panel.crop((x, y, x + _WIDTH, y + _HEIGHT)))
    return tiles


def read_indicators(image: Image.Image) -> list[str]:
    """Return exposed MJAI indicator codes, or [] if the entire row is uncertain."""
    width, height = image.size
    if width < 640 or height < 1 or abs(width / height - 16 / 9) > 0.08:
        return []
    refs = faces.references()
    if refs is None or not len(refs):
        return []
    corner = image.crop((0, 0, width // 5, height // 5))
    panel = corner.convert("RGB").resize((288, 162), Image.Resampling.BILINEAR)
    tiles = _visible_tiles(panel)
    if not tiles:
        return []
    # Compare the two best *distinct* labels across both themes. Indicators
    # never lift on hover, so the hand classifier's shifted crops don't apply.
    # A one-pixel dark border has a strong effect on a blank white dragon.
    # Keep both crops as alternatives for the same slot and label.
    inner = [tile.crop((1, 1, _WIDTH - 1, _HEIGHT - 1)) for tile in tiles]
    vectors = faces.features(tiles + inner).reshape(2, len(tiles), -1)
    scores = np.einsum("nbd,tcd->ntbc", vectors, refs).max(axis=(0, 1))
    best = scores.max(axis=1)
    second = np.partition(scores, -2, axis=1)[:, -2]
    if best.min() < 0.91 or (best - second).min() < 0.025:
        return []
    labels = [faces.LABELS[i] for i in scores.argmax(axis=1)]
    counts = Counter(label.removesuffix("r") for label in labels)
    red = [label for label in labels if label.endswith("r")]
    if max(counts.values()) > 4 or len(red) != len(set(red)):
        return []
    return labels

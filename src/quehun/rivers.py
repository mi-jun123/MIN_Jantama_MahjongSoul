"""Read only visible discards. Seats are self, right, opposite, left.

A projective transform makes the discard rows approximately rectangular.
Locate paper edges separately from the symbol ink. Never infer an obscured
tile from neighbours, the player's hand or the number of tiles left.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from PIL import Image

from . import faces
from .riichi_marks import locate_scoreboard

# Approximate first-face locations after flattening the four rivers. A thin
# side wall of each tile is visible on the side facing the camera.
_ANCHORS = ((30, 42), (46, 53), (32, 66), (17, 56))
_TURNS = (None, Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_90)


@dataclass(frozen=True)
class Slot:
    seat: int
    index: int
    sideways: bool
    x: int
    y: int
    width: int
    height: int
    rim: float


class Match(NamedTuple):
    slot: Slot
    label: str
    quality: float
    margin: float
    bars: str | None = None


def _views(image, center):
    # Inverse perspective relative to the centre of the in-game score panel.
    # One nominal tile pitch is 32 pixels on this plane. The imagery is
    # foreshortened along y and wider near the bottom edge of the board.
    cx, cy, scale = center
    # Snap the normal tab capture to its fixed geometry. This avoids small
    # movements from different score digits changing a stable river reading.
    if abs(cx - 720) <= 6 and abs(cy - 316) <= 6 and abs(scale - 1) <= 0.03:
        cx, cy, scale = 720, 316, 1
    z = 1 + 9 * 0.018
    perspective = (
        43.6 * scale / (32 * z),
        -cx * 0.018 / (32 * z),
        cx - 9 * 43.6 * scale / z,
        0,
        (29.9 * scale - cy * 0.018) / (32 * z),
        cy - 9 * 29.9 * scale / z,
        0,
        -0.018 / (32 * z),
    )
    plane = image.transform(
        (576, 576), Image.Transform.PERSPECTIVE, perspective, Image.Resampling.BILINEAR
    )
    for turn in _TURNS:
        side = plane.transpose(turn) if turn else plane
        yield side.crop((160, 339, 448, 560))


def _rims(view):
    r, g, b = np.asarray(view).astype(np.float32).transpose(2, 0, 1)
    low = np.minimum(np.minimum(r, g), b)
    high = np.maximum(np.maximum(r, g), b)
    paper = ((low - 127) / 63).clip(0, 1) * ((42 - (high - low)) / 19).clip(0, 1)
    # Smooth area estimates from integral sums keep detection independent of
    # the symbol. White dragons must have the same four borders as other tiles.
    a = np.pad(paper, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def area(x, y, w, h):
        return (a[y + h, x + w] + a[y, x] - a[y, x + w] - a[y + h, x]) / (w * h)

    def score(x, y, w, h):
        left, right = area(x, y + 3, 2, h - 6), area(x + w - 2, y + 3, 2, h - 6)
        top, bottom = area(x + 3, y, w - 6, 2), area(x + 3, y + h - 2, w - 6, 2)
        sx = area(x - 2, y + 3, 2, h - 6) + area(x + w, y + 3, 2, h - 6)
        sy = area(x + 3, y - 2, w - 6, 2) + area(x + 3, y + h, w - 6, 2)
        return left + right + top + bottom - 0.63 * (sx + sy)

    return score


def _locations(rim, seat, sideways):
    origin_x, origin_y = _ANCHORS[seat]
    dx = np.arange(-12, 15)
    dy = np.arange(-14, 11)
    # Each line normally starts a new group of six. Declaration tiles are
    # laid across the river, shifting later cells on that line by ~10 px.
    x = origin_x + np.arange(6)[:, None] * 32 + dx
    y = origin_y + np.arange(3)[:, None] * 42 + dy + (5 if sideways else 0)
    x = x.clip(2, 244)
    y = y.clip(2, 177)
    size = [(29, 39), (30, 40), (31, 41)]
    if sideways:
        size = [(h, w) for w, h in size]
    values = np.stack([rim(x.ravel()[None, :], y.ravel()[:, None], w, h) for w, h in size])
    grid = values.reshape((3, 3, len(dy), 6, len(dx))).transpose(1, 3, 0, 2, 4)
    scores = grid - abs(dx) * 0.018 - abs(dy[:, None]) * 0.06
    slots = []
    for row in range(3):
        for col in range(6):
            cell = scores[row, col]
            k, i, j = np.unravel_index(cell.argmax(), cell.shape)
            strength = float(grid[row, col, k, i, j])
            if strength < (2.20 if sideways else 1.92):
                continue
            slots.append(
                Slot(seat, row * 6 + col, sideways, int(x[col, j]), int(y[row, i]), *size[k], strength)
            )
    return slots


def _bars(pixels, slot):
    """Check the upper numeral of a likely 1m or 2m before using it in defence.

    The large shared red symbol can dominate the whole-tile similarity.
    A single dark stroke has a narrow peak. Two strokes need two separated
    peaks, a lighter valley between them and a longer lower stroke.
    """
    if slot.sideways:
        return None
    y = (2, 5, 6, 4)[slot.seat]
    levels = pixels[y : y + 15, 5:25, :].min(axis=2).mean(axis=1)
    ink = 1 - levels / max(levels.max(), 1)
    peak = int(ink.argmax())
    if (
        4 <= peak <= 9
        and ink[peak] > 0.42
        and ink.sum() < 2.65
        and ink.sum() - ink[peak - 3 : peak + 4].sum() < 0.32
    ):
        return "1m"
    if 8 <= peak <= 13 and ink[peak] > 0.32 and ink.sum() < 3.75:
        above = int(ink[1 : peak - 3].argmax()) + 1
        valley = ink[above + 1 : peak].min()
        if ink[above] > 0.17 and ink[above] < 0.90 * ink[peak] and valley < ink[above] * 0.72:
            return "2m"
    return None


def _match(views, slots, refs):
    if not slots:
        return []
    crops = []
    for box in slots:
        x, y = box.x, box.y
        patch = views[box.seat].crop((x, y, x + box.width, y + box.height))
        if box.sideways:
            patch = patch.transpose(Image.Transpose.ROTATE_270)
        crops.append(np.asarray(patch.resize((30, 45), Image.Resampling.BILINEAR)))
    pixels = np.stack(crops).astype(np.float32)
    paper = pixels.max(axis=(1, 2), keepdims=True).clip(min=160)
    ink = np.maximum(0, 0.94 - pixels / paper)
    # Suppress the narrow side bevel and JPEG bleed from adjacent tiles.
    ink[:, :2] = ink[:, -2:] = 0
    ink[:, :, :2] = ink[:, :, -2:] = 0
    padded = np.pad(ink, ((0, 0), (7, 7), (4, 4), (0, 0)))
    # Offsets vary with which of the four sides faces the camera. Compare
    # several small translations before committing to a tile or colour.
    offsets = np.array([(0, -3), (1, 0), (0, 1), (-1, 0)])
    shifts = np.array([offsets[s.seat] for s in slots])
    is_side = np.array([s.sideways for s in slots])
    shifts[is_side] = np.column_stack((-shifts[is_side, 1], shifts[is_side, 0]))
    # Sum 3x3 cells with cancelling corner integrals, then index the
    # smaller 15x10 grids for all tested alignments in one pass.
    a = np.pad(padded.cumsum(axis=1).cumsum(axis=2), ((0, 0), (1, 0), (1, 0), (0, 0)))
    pooled = (a[:, 3:, 3:] + a[:, :-3, :-3] - a[:, 3:, :-3] - a[:, :-3, 3:]) / 9
    ys = 7 + shifts[:, 1, None, None] + np.arange(0, 45, 3)[None, :, None]
    xs = 4 + shifts[:, 0, None, None] + np.arange(0, 30, 3)[None, None, :]
    n = len(slots)
    queries = []
    for dx, dy in ((0, 0), (0, -2), (0, 2), (-1, 0), (1, 0), (-1, -2), (1, -2), (1, 2), (-1, 2)):
        mean = pooled[np.arange(n)[:, None, None], ys + dy, xs + dx]
        vector = np.column_stack((mean.reshape(n, -1), np.full(n, 1.1, dtype=np.float32)))
        queries.append(vector / np.linalg.norm(vector, axis=1, keepdims=True))
    logits = np.einsum("snd,tcd->stnc", np.stack(queries), refs).max(axis=0)
    best = logits.max(axis=0)
    ids = best.argmax(axis=1)
    top = best[np.arange(n), ids]
    runner = np.partition(best, -2, axis=1)[:, -2]
    matches = []
    for k, (s, i, q, r) in enumerate(zip(slots, ids, top, runner, strict=True)):
        label = faces.LABELS[i]
        bars = None
        if label in ("1m", "2m") and q > 0.845 and s.rim > 2.05:
            bars = _bars(pixels[k], s)
            if bars and best[k, faces.LABELS.index(bars)] < q - 0.075:
                bars = None
        matches.append(Match(s, label, float(q), float(q - r), bars))
    return matches


def _candidates(image):
    center = locate_scoreboard(image)
    if center is None:
        return []
    views = list(_views(image, center))
    slots = []
    for seat, view in enumerate(views):
        rim = _rims(view)
        for sideways in (False, True):
            slots.extend(_locations(rim, seat, sideways))
    return _match(views, slots, faces.references())


def _select(candidates):
    # Competing upright and rotated proposals for one cell are exclusive.
    # Most labels need both high similarity and a margin over the next
    # label. A very distinct shape can tolerate some loss of contrast.
    winners = {}
    for item in candidates:
        key = (item.slot.seat, item.slot.index)
        merit = item.quality + 0.038 * item.slot.rim
        if key not in winners or merit > winners[key][0]:
            winners[key] = (merit, item)
    result = [[None] * 18 for _ in range(4)]
    sideways = [False] * 4
    for _, (slot, label, quality, margin, bars) in winners.values():
        if label in ("1m", "2m"):
            if not bars:
                continue
            label = bars
        elif (quality < 0.875 or margin < 0.04) and not (
            quality >= 0.84 and margin >= 0.08 and slot.rim >= 2.35
        ):
            continue
        if slot.sideways:
            if quality < 0.90 or margin < 0.05 or slot.rim < 2.40:
                continue
            sideways[slot.seat] = True
        result[slot.seat][slot.index] = label
    return result, sideways


def read_river_slots(image):
    """Keep original cell indices so a recovered face is not a new discard."""
    if image.size != (1440, 810) or faces.references() is None:
        return [[], [], [], []], [False] * 4, [[], [], [], []]
    rows, sideways = _select(_candidates(image))
    slots = [[i for i, t in enumerate(row) if t] for row in rows]
    return [[t for t in river if t] for river in rows], sideways, slots


def read_rivers(image):
    """Ordered subsets for each seat. Unread cells are not filled."""
    rivers, sideways, _ = read_river_slots(image)
    return rivers, sideways

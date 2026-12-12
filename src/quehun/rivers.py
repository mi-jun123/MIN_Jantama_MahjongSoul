"""Read only visible discards. Seats are self, right, opposite, left.

A projective transform makes the discard rows approximately rectangular.
Locate paper edges separately from the symbol ink. Never infer an obscured
tile from neighbours, the player's hand or the number of tiles left.
"""

from dataclasses import dataclass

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
    scores = grid - abs(dx) * 0.018 - abs(dy[:, None]) * 0.028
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
    return [
        (s, faces.LABELS[i], float(q), float(q - r))
        for s, i, q, r in zip(slots, ids, top, runner, strict=True)
    ]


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
    # Keep only well-separated classes. The two top strokes in 2m can
    # contract into one at river resolution, so be stricter with 1m.
    winners = {}
    for item in candidates:
        slot, label, quality, margin = item
        key = (slot.seat, slot.index)
        merit = quality + 0.038 * slot.rim
        if key not in winners or merit > winners[key][0]:
            winners[key] = (merit, item)
    result = [[None] * 18 for _ in range(4)]
    sideways = [False] * 4
    for _, (slot, label, quality, margin) in winners.values():
        if quality < 0.875 or margin < 0.04:
            continue
        if label == "1m" and margin < 0.046:
            continue
        if slot.sideways:
            if quality < 0.90 or margin < 0.05 or slot.rim < 2.40:
                continue
            sideways[slot.seat] = True
        result[slot.seat][slot.index] = label
    return result, sideways


def read_rivers(image):
    """Ordered subsets for each seat; gaps and undetected cells are not filled."""
    if image.size != (1440, 810) or faces.references() is None:
        return [[], [], [], []], [False] * 4
    rows, sideways = _select(_candidates(image))
    return [[t for t in river if t] for river in rows], sideways

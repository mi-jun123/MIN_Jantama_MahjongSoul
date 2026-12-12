"""Fast recognition of a regular line of upright, light-background tiles.

Reference descriptors are generated locally by scripts/setup_vision.py.
Fallback to the general detector when the row or its classification is ambiguous.
"""

from functools import lru_cache

import numpy as np
from PIL import Image

from .mortal.artifacts import model_dir

LABELS = tuple(f"{n}{s}" for s in "mps" for n in range(1, 10)) + tuple("ESWNPFC") + ("5mr", "5pr", "5sr")
FEATURE_FILE = "face-ink-v1.npz"


def features(tiles):
    # Compare the shape and color of printed ink, independent of exact resolution.
    pixels = np.stack(
        [
            np.asarray(tile.resize((10, 15), Image.Resampling.BILINEAR), dtype=np.float32)
            for tile in tiles
        ]
    )
    light = pixels.max(axis=(1, 2), keepdims=True).clip(min=120)
    ink = np.maximum(0, 0.94 - pixels / light).reshape(len(tiles), -1)
    # Constant feature lets a nearly blank white dragon be recognized by low ink.
    ink = np.column_stack((ink, np.full(len(tiles), 1.1, dtype=np.float32)))
    return ink / np.linalg.norm(ink, axis=1, keepdims=True)


@lru_cache(maxsize=1)
def references():
    try:
        with np.load(model_dir() / FEATURE_FILE, allow_pickle=False) as archive:
            vectors = archive["vectors"]
            if vectors.shape[1:] == (len(LABELS), 451) and len(vectors) and np.isfinite(vectors).all():
                return vectors
    except (OSError, ValueError, KeyError):
        pass
    return None


def _runs(active):
    edges = np.diff(np.pad(active.astype(np.int8), 1))
    return list(
        zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True)
    )


def _bands(votes):
    # On shorter hands, a few rows of dense ink can split the upright
    # faces into two bands. Join narrow dips *inside* the row, never a
    # completely dark separator or a gap between different rows of tiles.
    peak = votes.max()
    bands = []
    for start, end in _runs(votes > max(16, peak * 0.28)):
        if bands:
            y, edge = bands[-1]
            if start - edge <= (edge - y) * 0.09 and votes[edge:start].min() > peak * 0.08:
                bands[-1] = y, end
                continue
        bands.append((start, end))
    return sorted(bands, key=lambda span: span[1] - span[0], reverse=True)


def _boxes(face, y, bottom):
    height = bottom - y
    if height < 28 or y < 1 or bottom >= face.shape[0]:
        return []

    def has_body(left, right):
        # Even a face raised by a third still covers the middle of the band.
        # A bright patch of felt above a missing slot has no lower body.
        return face[y + height // 2 : bottom, left:right].mean() > 0.035

    counts = face[y:bottom].sum(axis=0)
    boxes = []
    for left, right in _runs(counts > 0.07 * height):
        width = right - left
        if width < 0.55 * height or counts[left:right].mean() < 0.27 * height:
            continue
        if not has_body(left, right):
            continue
        if width <= 0.74 * height:
            boxes.append((left, y, right, bottom))
        elif 1.18 * height < width < 1.37 * height:
            # Two adjoining tiles can have a thin separator broken by the
            # hover highlight. Both halves must still pass classification.
            center = (left + right) // 2
            boxes.extend(((left, y, center, bottom), (center, y, right, bottom)))
    # Dense marks (especially 8p) can split a raised tile into several
    # narrow columns. Search for one complete face at its *actual* height.
    # Require a light upper margin outside the baseline and no intersection
    # with the tiles we already found. Do not assume a gap represents a tile.
    if len(boxes) >= 4:
        for ratio in (1 / 3, 0.24, 0.16):
            dy = min(y, round(height * ratio))
            if dy < 3:
                continue
            raised = face[y - dy : bottom - dy].sum(axis=0)
            for left, right in _runs(raised > 0.11 * height):
                if not 0.58 * height <= right - left <= 0.70 * height:
                    continue
                if any(x < right - 3 and end > left + 3 for x, _, end, _ in boxes):
                    continue
                if (
                    face[y - dy : y, left:right].mean() < 0.43
                    or raised[left:right].mean() < 0.48 * height
                    or not has_body(left, right)
                ):
                    continue
                # Keep the baseline here. The classifier compares several
                # offsets, including intermediate frames during a hover.
                boxes.append((left, y, right, bottom))
        boxes.sort()
    if len(boxes) not in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14):
        return []
    if len(boxes) <= 5:
        # Short open hands must still occupy the normal upright area. A
        # right-aligned open set is never a one- or two-tile concealed row.
        if boxes[0][0] >= face.shape[1] * 0.30 or bottom < face.shape[0] * 0.65:
            return []
    width = sorted(right - left for left, _, right, _ in boxes)[len(boxes) // 2]
    for i, (left, _, right, _) in enumerate(boxes):
        if not 0.90 * width < right - left < 1.10 * width:
            return []
        if i:
            gap = (left - boxes[i - 1][2]) / width
            if gap > (0.62 if i == len(boxes) - 1 else 0.18):
                return []
    return boxes


def row_boxes(image):
    # Upright hand on the left, shorter sideways calls on the right. The
    # open sets can outvote a short hand, so retry with a left-side anchor.
    raster = np.asarray(image)
    face = (raster[:, :, 0] > 163) & (raster[:, :, 1] > 157) & (raster[:, :, 2] > 153)
    tried = set()
    for end in (image.width, round(image.width * 0.52), round(image.width * 0.28)):
        for bounds in _bands(np.count_nonzero(face[:, :end], axis=1)):
            if bounds in tried:
                continue
            tried.add(bounds)
            boxes = _boxes(face, *bounds)
            if boxes:
                return boxes
    return []


def _position_features(image, boxes):
    tiles = []
    for x, y, right, bottom in boxes:
        tile = image.crop((x, max(0, y), right, min(image.height, bottom)))
        if y < 0:
            # When a narrow crop clips the top edge, substitute neutral felt
            # colored like the tile paper. Never generate missing marks.
            paper = Image.new("RGB", (right - x, bottom - y), (221, 221, 221))
            paper.paste(tile, (0, -y))
            tile = paper
        tiles.append(tile)
    return features(tiles)


def classify(image, boxes, refs):
    query = _position_features(image, boxes)
    # One theme for the whole hand prevents individual ambiguous tiles from
    # silently switching themes. Compare the closest two different classes.
    scores = np.einsum("bd,tcd->tbc", query, refs)
    profile = scores.max(axis=2).mean(axis=1).argmax()
    best = scores[profile]
    # Hover lifts one tile vertically, without moving any neighbouring
    # slots. Only realign the ambiguous slot. Never carry its previous label.
    uncertain = np.flatnonzero(best.max(axis=1) < 0.91)
    if 0 < len(uncertain) <= 2 and len(uncertain) < len(boxes):
        for i in uncertain:
            left, y, right, bottom = boxes[i]
            height = bottom - y
            shifted = [
                (left, y - dy, right, bottom - dy)
                for dy in {round(height * ratio) for ratio in (0.08, 0.16, 0.24, 0.30, 1 / 3, 0.37)}
                if y - dy >= -0.19 * height
            ]
            if not shifted:
                continue
            alternatives = np.einsum("bd,cd->bc", _position_features(image, shifted), refs[profile])
            winner = alternatives[alternatives.max(axis=1).argmax()]
            if winner.max() > max(0.88, best[i].max() + 0.025):
                best[i] = winner
    indices = best.argmax(axis=1)
    top = best[np.arange(len(indices)), indices]
    runner_up = np.partition(best, -2, axis=1)[:, -2]
    return [LABELS[i] for i in indices], top, top - runner_up


def fast_read(image):
    refs = references()
    if refs is None:
        return None
    boxes = row_boxes(image)
    if not boxes:
        return None
    tiles, quality, margin = classify(image, boxes, refs)
    if min(quality) < 0.84 or min(margin) < 0.025:
        return None
    return tiles

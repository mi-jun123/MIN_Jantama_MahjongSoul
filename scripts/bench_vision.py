"""Offline, single-frame OCR regression on a local verified.csv and its PNG/JPEG files.

Example: python scripts/bench_vision.py reports/vision-research/samples --verify --repeat 3

The fixed bottom crop approximates Canvas with Pillow. No browser, black-bar
detection or two-frame confirmation. The timed section is just live._frame.
The first _frame call in a fresh process is timed separately. Warm P50 and P95
use nearest rank. Rows are counted once regardless of repeat. Reports omit paths,
source URLs, notes and images. Tile positions and CSV line numbers are one-based.

Exact hands include rejected readings if every tile matches. Empty hand labels
are rejection-only controls and do not affect exact hand accuracy. False
positives are recommendations on non-discard frames. Incorrect recommendations
include those as well as suggestions after reading a discard frame incorrectly.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from math import ceil, floor
from pathlib import Path
from time import perf_counter

from fastapi import HTTPException
from riichienv import calculate_shanten

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun import live, vision  # noqa: E402
from quehun.game import tile  # noqa: E402

STATES = ("ready", "waiting", "checking", "complete")
DECK = tuple(tile(i) for i in range(136))
COPIES = {name: [i for i, face in enumerate(DECK) if face == name] for name in set(DECK)}


def parse_tiles(text: str) -> list[str]:
    """Compact notation in screen order. Zero denotes a red five."""
    text = "".join(text.split())
    if not re.fullmatch(r"(?:[0-9]+[mps]|[1-7]+z)*", text):
        raise ValueError("invalid compact tile label")
    result = []
    for digits, suit in re.findall(r"([0-9]+)([mpsz])", text):
        for n in digits:
            if suit == "z":
                result.append("ESWNPFC"[int(n) - 1])
            else:
                result.append(f"5{suit}r" if n == "0" else n + suit)
    return result


def truth(row: dict) -> tuple[list[str], str]:
    hand = parse_tiles(row["hand"])
    draw = parse_tiles(row["draw"])
    if draw and (len(draw) != 1 or len(hand) not in (1, 4, 7, 10, 13)):
        raise ValueError("draw must be a single tile after a waiting hand")
    hand.extend(draw)
    if not hand:
        return [], "checking"  # Explicit negative sample, e.g. a blank table
    if len(hand) > 14 or len(hand) % 3 == 0:
        raise ValueError("invalid concealed tile count")
    if Counter(hand + parse_tiles(row.get("melds", ""))) - Counter(DECK):
        raise ValueError("impossible tile multiplicity")
    if len(hand) % 3 == 1:
        return hand, "waiting"
    ids = [COPIES[name][hand[:i].count(name)] for i, name in enumerate(hand)]
    return hand, "complete" if calculate_shanten(ids) == -1 else "ready"


def _local_file(folder: Path, name: str, root: Path | None = None) -> Path:
    if not name or ":" in name or name.startswith(("/", "\\")):
        raise ValueError("expected a local filename")
    path = folder / name.replace("\\", "/")
    if not path.resolve().is_relative_to((root or folder).resolve()):
        raise ValueError("expected a local filename within the allowed image directory")
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing local file or symbolic link")
    return path


def _sample(
    folder: Path, row: dict, verify_url: bool, verify_sha256: bool, root: Path | None = None
) -> bytes:
    path = _local_file(folder, row["filename"], root)
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise ValueError("expected PNG or JPEG")
    if verify_url:
        sidecar = _local_file(path.parent, path.with_suffix(".url.txt").name, root)
        urls = sidecar.read_text(encoding="utf-8-sig").splitlines()
        if not urls or not urls[0] or urls[0] != row.get("url"):
            raise ValueError("URL does not match local sidecar")
        if len(urls) > 1 and urls[1] != row.get("source_page"):
            raise ValueError("source page does not match local sidecar")
    raw = path.read_bytes()
    if verify_sha256 and sha256(raw).hexdigest() != row.get("sha256", "").lower():
        raise ValueError("SHA-256 mismatch")
    return raw


def hand_band(data: bytes, row: dict, width: int, top: float) -> bytes:
    """Only the selected region is encoded and passed to the service."""
    from PIL import Image

    with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as original:
        w, h = original.size
        if int(row.get("width") or w) != w or int(row.get("height") or h) != h:
            raise ValueError("image dimensions differ from manifest")
        start = floor(h * top + 0.5)  # Math.round in live-source.js
        height = h - start
        if not height:
            raise ValueError("empty crop")
        scale = min(1, width / w, 1080 / height)
        size = (floor(w * scale + 0.5), floor(height * scale + 0.5))
        band = original.crop((0, start, w, h))
        if band.has_transparency_data:
            # The client uses an opaque Canvas, initially black.
            background = Image.new("RGB", band.size)
            band = band.convert("RGBA")
            background.paste(band, mask=band.getchannel("A"))
            band = background
        else:
            band = band.convert("RGB")
        if band.size != size:
            band = band.resize(size, Image.Resampling.BILINEAR)
        stream = BytesIO()
        band.save(stream, format="JPEG", quality=94)
        return stream.getvalue()


def tile_errors(expected: list[str], actual: list[str]) -> list[dict]:
    """Minimum edits avoid shifting all downstream positions after a missed tile."""
    m, n = len(expected), len(actual)
    cost = [list(range(n + 1))] + [[i] + [0] * n for i in range(1, m + 1)]
    for i, a in enumerate(expected, 1):
        for j, b in enumerate(actual, 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1, cost[i - 1][j - 1] + (a != b))
    edits = []
    while m or n:
        if m and n and expected[m - 1] == actual[n - 1]:
            m, n = m - 1, n - 1
        elif m and n and cost[m][n] == cost[m - 1][n - 1] + 1:
            edits.append(
                dict(
                    kind="replace",
                    position=m,
                    read_position=n,
                    expected=expected[m - 1],
                    read=actual[n - 1],
                )
            )
            m, n = m - 1, n - 1
        elif m and cost[m][n] == cost[m - 1][n] + 1:
            edits.append(dict(kind="missing", position=m))
            m -= 1
        else:
            edits.append(dict(kind="extra", read_position=n))
            n -= 1
    return edits[::-1]


def summarize(records: list[dict]) -> dict:
    """Separate spurious advice on negative frames from advice on misread tiles."""
    total = len(records)
    if not total:
        raise ValueError("empty verified.csv")
    expected = Counter(r["expected"] for r in records)
    actual = Counter(r["actual"] for r in records)
    correct = sum(not r["errors"] and r["actual"] == "ready" == r["expected"] for r in records)
    false_positive = sum(r["actual"] == "ready" and r["expected"] != "ready" for r in records)
    labelled = total - expected["checking"]
    exact = sum(not r["errors"] and r["expected"] != "checking" for r in records)
    matched = sum(not r["errors"] and r["actual"] == r["expected"] != "checking" for r in records)
    rejected_controls = sum(r["expected"] == r["actual"] == "checking" for r in records)

    def rate(part, whole):
        return round(part / whole, 6) if whole else None

    return {
        "samples": total,
        "expected": {k: expected[k] for k in STATES},
        "actual": {k: actual[k] for k in STATES},
        "rates": {k: rate(actual[k], total) for k in STATES},
        "labelled_hands": labelled,
        "exact_hands": exact,
        "exact_hand_rate": rate(exact, labelled),
        "exact_hand_and_status": matched,
        "exact_hand_and_status_rate": rate(matched, labelled),
        "correctly_rejected_controls": rejected_controls,
        "correct_frame_rate": rate(matched + rejected_controls, total),
        "correct_recommendations": correct,
        "recommendation_coverage": rate(correct, expected["ready"]),
        "false_positives": false_positive,
        "false_positive_rate": rate(false_positive, total - expected["ready"]),
        "incorrect_recommendations": actual["ready"] - correct,
        "incorrect_recommendation_rate": rate(actual["ready"] - correct, actual["ready"]),
        "tile_errors": dict(Counter(e["kind"] for r in records for e in r["errors"])),
        "exceptions": [r for r in records if r["errors"] or r["expected"] != r["actual"]],
    }


def benchmark(
    folder: Path,
    *,
    width=1440,
    top=0.72,
    repeat=1,
    verify_url=False,
    verify_sha256=False,
    image_root=None,
):
    if not 160 <= width <= 2048 or not 0 <= top <= 0.95 or repeat < 1:
        raise ValueError("expected width 160..2048, top 0..0.95 and repeat >= 1")
    if any(str(path).startswith(("//", "\\\\")) for path in (folder, image_root)):
        raise ValueError("local directory required")
    records, latency = [], []
    fingerprint = sha256()
    images, hands = set(), set()
    cold = None
    with _local_file(folder, "verified.csv").open(encoding="utf-8-sig", newline="") as manifest:
        rows = csv.DictReader(manifest)
        if not {"filename", "hand", "draw"}.issubset(rows.fieldnames or []):
            raise ValueError("verified.csv requires filename, hand and draw columns")
        for row in rows:
            try:
                if None in row or None in row.values():
                    raise ValueError("malformed CSV row")
                expected, status = truth(row)
                raw = _sample(folder, row, verify_url, verify_sha256, image_root)
                digest = sha256(raw).digest()
                fingerprint.update(digest + json.dumps(expected).encode())
                images.add(digest)
                if expected:
                    hands.add(tuple(expected))
                frame = hand_band(raw, row, width, top)
                previous = None
                for _ in range(repeat + (cold is None)):
                    start = perf_counter()
                    reply = live._frame(frame)
                    elapsed = (perf_counter() - start) * 1000
                    if cold is None:
                        cold = round(elapsed, 3)
                    else:
                        latency.append(elapsed)
                    reading = reply["status"], tuple(reply["hand"])
                    if reading[0] not in STATES or any(t not in COPIES for t in reading[1]):
                        raise ValueError("invalid OCR response")
                    if previous is not None and previous != reading:
                        raise ValueError("inconsistent repeated readings")
                    previous = reading
                records.append(
                    dict(
                        line=rows.line_num,
                        expected=status,
                        actual=reply["status"],
                        errors=tile_errors(expected, reply["hand"]) if expected else [],
                    )
                )
            except (ValueError, HTTPException, OSError) as exc:
                reason = exc.detail if isinstance(exc, HTTPException) else str(exc)
                raise ValueError(f"verified.csv line {rows.line_num}: {reason}") from exc
    summary = summarize(records)
    latency.sort()
    # Read only after timing so importing the model cannot prime the cold call.
    faces = sys.modules.get("quehun.faces")
    refs = faces.references() if faces is not None else None
    return {
        "settings": dict(
            width=width,
            top=top,
            jpeg_quality=94,
            repeat=repeat,
            verify_url=verify_url,
            verify_sha256=verify_sha256,
        ),
        "dataset_sha256": fingerprint.hexdigest(),
        "distinct_image_files": len(images),
        "distinct_ordered_hands": len(hands),
        "model_sha256": vision.MODEL_SHA256,
        "face_vectors_sha256": sha256(refs.tobytes()).hexdigest() if refs is not None else None,
        "versions": {p: version(p) for p in ("Pillow", "numpy", "onnxruntime", "mahjong-detector")},
        **summary,
        "frame_ms": {
            "cold": cold,
            "warm_calls": len(latency),
            **{f"p{p}": round(latency[ceil(p / 100 * len(latency)) - 1], 3) for p in (50, 95)},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="local directory containing verified.csv and images")
    parser.add_argument(
        "--image-root", type=Path, help="allowed base for relative image paths (default: CSV folder)"
    )
    parser.add_argument(
        "--width", type=int, default=1440, help="max pixel width (1440 live, 1920 still)"
    )
    parser.add_argument(
        "--top", type=float, default=0.72, help="crop start as fraction (0.72) or percent (72)"
    )
    parser.add_argument("--repeat", type=int, default=1, help="timed passes per sample after cold start")
    parser.add_argument("--verify-url", action="store_true", help="compare adjacent .url.txt locally")
    parser.add_argument(
        "--verify-sha256", action="store_true", help="verify image bytes against manifest"
    )
    parser.add_argument("--verify", action="store_true", help="enable both local checks")
    parser.add_argument("--output", type=Path, help="optional local .json report")
    args = parser.parse_args()
    try:
        output = args.output
        if output and (
            output.suffix.lower() != ".json"
            or str(output).startswith(("//", "\\\\"))
            or output.is_symlink()
        ):
            raise ValueError("expected a local .json output")
        report = benchmark(
            args.folder,
            width=args.width,
            top=args.top / 100 if args.top > 1 else args.top,
            repeat=args.repeat,
            verify_url=args.verify or args.verify_url,
            verify_sha256=args.verify or args.verify_sha256,
            image_root=args.image_root,
        )
        text = json.dumps(report, indent=2)
        if output:
            output.write_text(text + "\n", encoding="utf-8")
        print(text)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""Compare named slots and riichi seats in local public screenshots.

All labels are read from the checked-in manifest. Hash verification is
mandatory because a changed screenshot invalidates all of its positions.
No network access, image exports, or account information are needed.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quehun.faces import LABELS, references  # noqa: E402
from quehun.riichi_marks import read_riichi_marks  # noqa: E402
from quehun.rivers import _candidates, _select  # noqa: E402

MANIFEST = ROOT / "tests" / "fixtures" / "vision" / "rivers" / "verified.csv"
SEATS = ("self", "next", "opposite", "previous")
# Some public samples are whole-desktop screenshots. The normal shared tab
# excludes browser controls. --framed keeps them as an alignment stress test.
BOARD = {
    "public-05.png": (0, 84, 2075, 1251),
    "public-10.jpg": (168, 148, 1824, 1080),
    "public-17.png": (0, 63, 1280, 783),
    "public-96.png": (0, 59, 1200, 734),
}


def _frame(source, width):
    if width:
        source = source.resize(
            (width, round(width * source.height / source.width)), Image.Resampling.BILINEAR
        )
    w, h = source.size
    board_width = min(w, h * 16 / 9)
    board_height = board_width * 9 / 16
    bounds = (
        (w - board_width) / 2,
        (h - board_height) / 2,
        (w + board_width) / 2,
        (h + board_height) / 2,
    )
    board = source.resize((1440, 810), Image.Resampling.BILINEAR, box=bounds)
    mask = Image.new("RGB", board.size)
    for area in ((0, 0, 288, 162), (360, 146, 1080, 664), (504, 88, 936, 146)):
        mask.paste(board.crop(area), area[:2])
    buf = BytesIO()
    mask.save(buf, format="JPEG", quality=94)
    buf.seek(0)
    with Image.open(buf) as img:
        return img.convert("RGB")


def compare(record, rows, declared):
    result = Counter()
    flags = record["riichi"]
    if len(flags) != 4 or not set(flags) <= {"0", "1"}:
        raise ValueError("Invalid riichi labels")
    for key, expected_flag, detected, slots in zip(SEATS, flags, declared, rows, strict=True):
        if detected:
            result["riichi_correct" if expected_flag == "1" else "riichi_spurious"] += 1
        else:
            result["riichi_missed" if expected_flag == "1" else "undeclared_correct"] += 1
        if record[key] == "?":
            result["unlabelled_rivers"] += 1
            continue
        tiles = record[key].split()
        if len(tiles) > len(slots) or not set(tiles) <= set(LABELS):
            raise ValueError("Invalid river labels")
        result["labelled_tiles"] += len(tiles)
        result["labelled_rivers"] += 1
        truth = tiles + [None] * (len(slots) - len(tiles))
        result["exact_rivers"] += int(slots == truth)
        for value, wanted in zip(slots, truth, strict=True):
            if value is not None:
                result["correct_tiles" if value == wanted else "wrong_tiles"] += 1
            elif wanted is not None:
                result["skipped_tiles"] += 1
    return result


def benchmark(folder, widths, *, framed=False):
    if references() is None:
        raise ValueError("Install vision templates first")
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    results = {}
    for width in widths:
        totals = Counter()
        times = []
        problems = []
        for row in records:
            name = row["filename"]
            data = (folder / name).read_bytes()
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"{name} differs from the labelled source")
            with Image.open(BytesIO(data)) as raw:
                source = raw.convert("RGB")
            if name in BOARD and not framed:
                source = source.crop(BOARD[name])
            frame = _frame(source, width)
            start = perf_counter()
            slots, turns = _select(_candidates(frame))
            flags = [a or b for a, b in zip(turns, read_riichi_marks(frame), strict=True)]
            times.append((perf_counter() - start) * 1000)
            checked = compare(row, slots, flags)
            totals.update(checked)
            if checked["wrong_tiles"] or checked["riichi_spurious"] or checked["riichi_missed"]:
                problems.append(name)
        results[str(width or "original")] = {
            **{
                key: totals[key]
                for key in (
                    "labelled_rivers",
                    "unlabelled_rivers",
                    "exact_rivers",
                    "labelled_tiles",
                    "correct_tiles",
                    "wrong_tiles",
                    "skipped_tiles",
                    "riichi_correct",
                    "riichi_missed",
                    "riichi_spurious",
                    "undeclared_correct",
                )
            },
            "problems": problems,
            "p50_ms": round(median(times), 1),
            "p95_ms": round(sorted(times)[ceil(0.95 * len(times)) - 1], 1),
        }
    return {"sources": len(records), "framed": framed, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--widths", nargs="+", type=int, default=[0], help="0 means original input size")
    parser.add_argument("--framed", action="store_true")
    args = parser.parse_args()
    if any(w != 0 and not 640 <= w <= 3840 for w in args.widths):
        parser.error("Specify 0 or widths in 640..3840")
    report = benchmark(args.folder, args.widths, framed=args.framed)
    print(json.dumps(report, indent=2))
    if any(
        r["wrong_tiles"] or r["riichi_spurious"] or not r["correct_tiles"]
        for r in report["results"].values()
    ):
        raise SystemExit(1)

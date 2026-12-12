"""Check local public samples without downloading or exporting any pixels.

Run `python scripts/bench_indicators.py reports/vision-research`. Expected
labels describe the visible indicators. The same source may appear at several
scales or turns. These checks measure regression, not independent games.
"""

import argparse
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.indicators import read_indicators  # noqa: E402

# Input filenames are local research identifiers only. No user frames.
CASES = {
    "reference.jpg": "W",
    "samples/ingame01.png": "9s",
    "samples/ingame02.png": "8p",
    "samples/ingame03.png": "5s",
    "samples/public-06.jpg": "9m",
    "samples/public-08.png": "6m 7m",
    "samples/public-09.jpg": "C",
    "samples/public-10.jpg": "5m",
    "samples/public-11.jpg": "5m",
    "samples/public-17.png": "3s",
    "samples/public-23.png": "S",
    "samples/public-24.png": "6s",
    "samples/public-25.png": "7p",
    "samples/public-27.png": "N",
    "samples/public-29.png": "6s",
    "samples/public-30.png": "6p",
    "samples/public-31.jpg": "W",
    "samples/public-32.jpg": "W",
    "samples/public-37.png": "6m",
    "samples/public-72.jpg": "4p",
    "samples/public-73.jpg": "2p",
    "samples/public-76.jpg": "7p",
    "samples/public-84.png": "3s",
    "samples/public-96.png": "P",
    "samples/public-102.png": "8s",
}


def _board(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    # Exclude the browser UI from the four samples that include it.
    if path.name == "public-10.jpg":
        return image.crop((168, 148, 1824, 1080))
    if image.size == (1280, 800):
        return image.crop((0, 63, 1280, 783))
    if image.size == (1200, 750):
        return image.crop((0, 59, 1200, 734))
    return image


def _masked_frame(board, width):
    resized = board.resize((width, round(width * 9 / 16)), Image.Resampling.BILINEAR)
    masked = Image.new("RGB", resized.size)
    masked.paste(resized.crop((0, 0, width // 5, resized.height // 5)))
    data = BytesIO()
    masked.save(data, format="JPEG", quality=94)
    data.seek(0)
    with Image.open(data) as decoded:
        return decoded.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--widths", nargs="+", type=int, default=[720, 960, 1280, 1440, 1920])
    args = parser.parse_args()
    if not all(640 <= width <= 3840 for width in args.widths):
        parser.error("Width must be between 640 and 3840.")
    counts = Counter()
    timings = []
    for name, expected in CASES.items():
        board = _board(args.folder / name)
        for width in args.widths:
            frame = _masked_frame(board, width)
            start = perf_counter()
            result = read_indicators(frame)
            timings.append(1000 * (perf_counter() - start))
            outcome = "match" if result == expected.split() else "wrong" if result else "rejected"
            counts[outcome] += 1
            if outcome != "match":
                print(f"{name} @ {width} expected {expected} got {result}")
    p95 = sorted(timings)[(95 * len(timings) - 1) // 100]
    print(f"{len(CASES)} sources, {len(timings)} evaluations, {dict(counts)}")
    print(f"Median {median(timings):.2f} ms, p95 {p95:.2f} ms (read_indicators only)")
    if counts["wrong"] or not counts["match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

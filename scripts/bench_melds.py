"""Offline check of own exposed sets using only the bottom 28% of public examples.

Run `python scripts/bench_melds.py reports/vision-research`. Widths and side
bars exercise the same examples repeatedly. They are not independent games.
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
from quehun.melds import read_melds  # noqa: E402

CASES = {
    "samples/public-06.jpg": (7, "W W W 3p 1p 2p"),
    "samples/public-08.png": (8, "8p 7p 9p C C C"),
    "samples/public-37.png": (8, "S S S W W W"),
    "samples/public-96.png": (10, "5s 5s 5s"),
    "samples/public-99.jpg": (8, "3m 3m 3m 5pr 5p 5p"),
    "cat-samples/public-01.jpg": (10, "N N N"),
    "cat-samples/public-20.png": (10, "W W W"),
    "cat-samples/public-52.jpg": (7, "F F F C C C"),
    "samples/public-07.png": (8, ""),  # partially obscured
    "samples/public-23.png": (11, ""),  # open kan
    "cat-samples/public-53.jpg": (11, ""),  # open kan
    "samples/public-05.png": (10, ""),  # no calls, deliberately wrong hand count
    "samples/public-31.jpg": (8, ""),
}


def _jpeg(strip, width, bars):
    if bars:
        wide = Image.new("RGB", (round(strip.width * 2.02 * 9 / 16), strip.height), (35, 35, 35))
        wide.paste(strip, ((wide.width - strip.width) // 2, 0))
        strip = wide
    size = width, round(strip.height * width / strip.width)
    buf = BytesIO()
    strip.resize(size, Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=94)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    results = Counter()
    times = []
    for filename, (hand_count, expected) in CASES.items():
        with Image.open(args.folder / filename) as source:
            box = 0, round(source.height * 0.72), source.width, source.height
            strip = source.crop(box).convert("RGB")
        for bars in (False, True):
            for width in (720, 960, 1200, 1280, 1440, 1920):
                sample = _jpeg(strip, width, bars)
                start = perf_counter()
                result = " ".join(read_melds(sample, hand_count))
                times.append((perf_counter() - start) * 1000)
                if result == expected:
                    results["identified" if result else "rejected"] += 1
                else:
                    results["incorrect" if result else "missed"] += 1
                    print(f"{filename} {width=} {bars=} {expected=} {result=}")
    print(f"{len(CASES)} sources, {len(times)} evaluations")
    print(
        f"Identified {results['identified']}, missed {results['missed']}, "
        f"incorrect {results['incorrect']}, correctly rejected {results['rejected']}"
    )
    p95 = sorted(times)[(95 * len(times) - 1) // 100]
    print(f"Median {median(times):.2f} ms, p95 {p95:.2f} ms (read_melds only)")
    if results["incorrect"] or not results["identified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

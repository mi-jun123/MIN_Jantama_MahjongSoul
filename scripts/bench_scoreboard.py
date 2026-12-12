"""Check the masked center display against manually transcribed public images.

Run `python scripts/bench_scoreboard.py reports/vision-research`. The two sets
separate files used for digit prototypes from other local examples. Files can
show the same match or even the same scene. Resizes are stress tests, not
independent trials. A wrong value (including one on a negative) fails the run.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from quehun.scoreboard import read_scoreboard  # noqa: E402
from scripts.bench_winds import _masked  # noqa: E402

# Self, right, opposite, left in hundreds, then remaining and round number.
# None means three players, obscured badges or a missing scoreboard.
CASES = {
    "cat-samples/public-01.jpg": None,
    "cat-samples/public-03.jpg": (211, 237, 292, 250, 42, 2),
    "cat-samples/public-20.png": None,
    "cat-samples/public-50.png": (250, 250, 250, 240, 8, 1),
    "cat-samples/public-52.jpg": (187, 168, 171, 444, 52, 3),
    "cat-samples/public-53.jpg": None,
    "cat-samples/public-59.png": (230, 260, 250, 250, 16, 2),
    "cat-samples/public-62.png": (43, 351, 486, 110, 46, 4),
    "reference.jpg": (250, 250, 250, 250, 31, 1),
    "samples/ingame01.png": (250, 250, 250, 250, 69, 1),
    "samples/ingame02.png": (223, 296, 255, 226, 55, 3),
    "samples/ingame03.png": (223, 270, 281, 226, 31, 4),
    "samples/public-01.jpg": (240, 482, 218, 50, 1, 2),
    "samples/public-05.png": (230, 250, 240, 270, 34, 2),
    "samples/public-06.jpg": (230, 200, 230, 340, 26, 2),
    "samples/public-07.png": (273, 250, 191, 276, 24, 3),
    "samples/public-08.png": (199, 349, 253, 189, 17, 2),
    "samples/public-09.jpg": (230, 340, 326, 104, 0, 1),
    "samples/public-10.jpg": (250, 198, 302, 240, 13, 2),
    "samples/public-102.png": (8, 165, 402, 425, 67, 2),
    "samples/public-11.jpg": (250, 250, 250, 250, 22, 1),
    "samples/public-12.jpg": None,
    "samples/public-17.png": (224, 276, 250, 250, 56, 2),
    "samples/public-23.png": None,
    "samples/public-24.png": (224, 237, 302, 237, 50, 2),
    "samples/public-25.png": (230, 211, 329, 230, 51, 2),
    "samples/public-27.png": (161, 178, 342, 309, 50, 2),
    "samples/public-29.png": (300, 300, 300, 300, 27, 1),
    "samples/public-30.png": (341, 227, 226, 206, 42, 1),
    "samples/public-31.jpg": (240, 250, 250, 250, 28, 1),
    "samples/public-32.jpg": (250, 250, 250, 250, 36, 1),
    "samples/public-37.png": (214, 340, 403, 243, 59, 3),
    "samples/public-72.jpg": (250, 240, 250, 240, 44, 1),
    "samples/public-73.jpg": (245, 337, 312, 106, 25, 2),
    "samples/public-76.jpg": (245, 288, 312, 145, 18, 3),
    "samples/public-84.png": (224, 276, 250, 250, 64, 2),
    "samples/public-96.png": (250, 250, 250, 250, 57, 1),
    "samples/public-99.jpg": (8, 165, 402, 425, 21, 2),
    "samples/public-13.jpg": (245, 288, 312, 145, 0, 2),
    "samples/public-15.png": (8, 165, 402, 425, 67, 2),
    "samples/public-16.png": (360, 300, 205, 135, 51, 1),
    "samples/public-20.png": (250, 250, 250, 250, 69, 1),
    "samples/public-21.png": (280, 227, 187, 306, 69, 1),
    "samples/public-26.png": None,
    "samples/public-53.jpg": (250, 250, 250, 250, 22, 1),
    "cat-samples/public-51.jpg": (320, 205, 332, 143, 46, 2),
    # Further unseen files. The first five follow one round.
    "samples/public-82.png": (224, 276, 250, 250, 68, 2),
    "samples/public-85.png": (224, 276, 250, 250, 60, 2),
    "samples/public-86.png": (224, 276, 250, 250, 56, 2),
    "samples/public-89.png": (224, 276, 250, 250, 52, 2),
    "samples/public-95.png": (224, 276, 250, 250, 48, 2),
    "cat-samples/public-55.png": (283, 216, 216, 285, 58, 2),
    "cat-samples/public-61.png": (250, 250, 250, 250, 69, 1),
    "cat-samples/public-00.jpg": None,
    "samples/public-00.jpg": None,
    "cat-samples/public-63.jpg": None,
    "cat-samples/public-04.png": None,
}

# Files used to compute the mean 8-by-10 templates in scoreboard.py.
CALIBRATION = {
    "cat-samples/public-03.jpg",
    "cat-samples/public-50.png",
    "cat-samples/public-52.jpg",
    "cat-samples/public-59.png",
    "cat-samples/public-62.png",
    "samples/ingame01.png",
    "samples/ingame02.png",
    "samples/ingame03.png",
    "samples/public-05.png",
    "samples/public-07.png",
    "samples/public-08.png",
    "samples/public-09.jpg",
    "samples/public-102.png",
    "samples/public-17.png",
    "samples/public-24.png",
    "samples/public-25.png",
    "samples/public-27.png",
    "samples/public-30.png",
    "samples/public-37.png",
    "samples/public-84.png",
    "samples/public-96.png",
}


def _expected(row):
    if row is None:
        return {}
    return {"scores": [v * 100 for v in row[:4]], "remaining": row[4], "kyoku": row[5]}


def benchmark(folder: Path, widths: list[int], verbose: bool = False) -> bool:
    counts = Counter()
    timings = []
    failure = False
    for name, row in CASES.items():
        group = "calibration" if name in CALIBRATION else "other"
        expected = _expected(row)
        with Image.open(folder / name) as image:
            frame = image.convert("RGBA").convert("RGB") if image.mode == "P" else image.convert("RGB")
        for width in widths:
            sample = _masked(frame, width)
            start = perf_counter()
            actual = read_scoreboard(sample)
            timings.append((perf_counter() - start) * 1000)
            for key in ("scores", "remaining", "kyoku"):
                if key not in actual:
                    state = "missed" if key in expected else "rejected"
                elif actual[key] != expected.get(key):
                    state = "wrong"
                    failure = True
                else:
                    state = "correct"
                counts[group, width, key, state] += 1
                if state == "wrong" or (verbose and state == "missed"):
                    print(f"{name} @ {width}: {key} expected {expected.get(key)}, got {actual.get(key)}")

    p95 = sorted(timings)[(95 * len(timings) - 1) // 100]
    print(f"{len(CASES)} files, {len(timings)} calls, median {median(timings):.2f} ms, p95 {p95:.2f} ms")
    for group in ("calibration", "other"):
        for width in widths:
            cells = []
            for key in ("scores", "remaining", "kyoku"):
                correct, missed, wrong, rejected = (
                    counts[group, width, key, state]
                    for state in ("correct", "missed", "wrong", "rejected")
                )
                cells.append(
                    f"{key} {correct} correct {missed} missed {wrong} wrong {rejected} rejected"
                )
                if width == 1440 and not correct:
                    failure = True
            print(group, width, *cells, sep=" | ")
    return not failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--widths", nargs="+", type=int, default=[1440, 512, 720, 960, 1280, 1920])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if any(not 320 <= width <= 3840 for width in args.widths):
        parser.error("widths must be between 320 and 3840")
    if not benchmark(args.folder, list(dict.fromkeys(args.widths)), args.verbose):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

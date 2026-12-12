"""Offline visual checks on local public examples of the center scoreboard.

Run `python scripts/bench_riichi_marks.py reports/vision-research`.
The four bits refer to self, right, opposite, left. An unobserved positive
is counted as missing. Repeated scales do not represent independent games.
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
from quehun.riichi_marks import read_riichi_marks  # noqa: E402

POSITIVE = {
    "samples/public-01.jpg": "0001",
    "samples/public-05.png": "1000",
    "samples/public-07.png": "0010",
    "samples/public-08.png": "0001",
    "samples/public-10.jpg": "0001",
    "samples/public-27.png": "0010",
    "samples/public-31.jpg": "1000",
    "samples/public-72.jpg": "0101",
    "samples/public-76.jpg": "0100",
    "cat-samples/public-03.jpg": "0010",
    "cat-samples/public-50.png": "0001",
    "cat-samples/public-59.png": "0100",
    "cat-samples/public-62.png": "1000",
}
NEGATIVE = (
    "reference.jpg",
    "samples/ingame01.png",
    "samples/ingame02.png",
    "samples/ingame03.png",
    "samples/public-06.jpg",
    "samples/public-09.jpg",
    "samples/public-11.jpg",  # riichi button, no declaration stick yet
    "samples/public-17.png",
    "samples/public-24.png",
    "samples/public-25.png",
    "samples/public-29.png",
    "samples/public-30.png",
    "samples/public-32.jpg",
    "samples/public-37.png",
    "samples/public-73.jpg",
    "samples/public-96.png",
    "samples/public-102.png",
    "cat-samples/public-01.jpg",  # a large emote near the scoreboard
)


def _masked(frame, width):
    size = width, round(width * frame.height / frame.width)
    sample = frame.resize(size, Image.Resampling.BILINEAR)
    sample = sample.resize((1440, round(1440 * size[1] / size[0])), Image.Resampling.BILINEAR)
    mask = Image.new("RGB", sample.size)
    region = (360, round(sample.height * 0.18), 1080, round(sample.height * 0.82))
    mask.paste(sample.crop(region), region[:2])
    buf = BytesIO()
    mask.save(buf, format="JPEG", quality=94)
    buf.seek(0)
    with Image.open(buf) as image:
        return image.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    times = []
    totals = Counter()
    for name, truth in {**POSITIVE, **dict.fromkeys(NEGATIVE, "0000")}.items():
        with Image.open(args.folder / name) as source:
            screen = source.convert("RGB")
        frames = [screen]
        if name == "samples/public-10.jpg":
            frames.append(screen.crop((168, 148, 1824, 1080)))
        for frame in frames:
            for width in (720, 960, 1280, 1440, 1920):
                panel = _masked(frame, width)
                start = perf_counter()
                marks = read_riichi_marks(panel)
                times.append(1000 * (perf_counter() - start))
                flags = "".join("1" if value else "0" for value in marks)
                if truth != flags:
                    print(f"{name} @ {width} expected {truth} got {flags}")
                totals.update(a + b for a, b in zip(truth, flags, strict=True))
    print(f"{len(POSITIVE) + len(NEGATIVE)} sources, {len(times)} evaluations")
    print(f"Found {totals['11']}, missed {totals['10']}, spurious {totals['01']}, absent {totals['00']}")
    p95 = sorted(times)[(95 * len(times) - 1) // 100]
    print(f"Median {median(times):.2f} ms, p95 {p95:.2f} ms (read_riichi_marks only)")
    if totals["01"] or not totals["11"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

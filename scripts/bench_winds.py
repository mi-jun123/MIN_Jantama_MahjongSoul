"""Score masked wind recognition on locally available public screenshots.

Run `python scripts/bench_winds.py reports/vision-research`. Add `--extra`
for a separate set of locally collected examples. No images are retained.
Different widths and consecutive screenshots do not represent independent games.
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
from quehun.winds import read_winds  # noqa: E402

# Seat then round, manually read. '--' requires abstention on both fields.
# English round labels are included in the denominator, even when skipped.
CASES = {
    "cat-samples/public-01.jpg": "--",  # an emote covers the dealer
    "cat-samples/public-03.jpg": "WE",
    "cat-samples/public-20.png": "--",  # animated hand
    "cat-samples/public-50.png": "EE",
    "cat-samples/public-52.jpg": "SE",
    "cat-samples/public-53.jpg": "--",  # three-player
    "cat-samples/public-59.png": "SE",
    "cat-samples/public-62.png": "ES",
    "reference.jpg": "NE",
    "samples/ingame01.png": "SE",
    "samples/ingame02.png": "NE",
    "samples/ingame03.png": "WE",
    "samples/public-01.jpg": "NE",
    "samples/public-05.png": "NE",
    "samples/public-06.jpg": "WE",
    "samples/public-07.png": "NE",
    "samples/public-08.png": "WE",
    "samples/public-09.jpg": "WE",
    "samples/public-10.jpg": "NE",
    "samples/public-102.png": "WS",
    "samples/public-11.jpg": "NE",
    "samples/public-12.jpg": "--",  # three-player
    "samples/public-17.png": "SE",
    "samples/public-23.png": "--",  # three-player
    "samples/public-24.png": "NE",
    "samples/public-25.png": "WE",
    "samples/public-27.png": "NS",
    "samples/public-29.png": "WE",
    "samples/public-30.png": "ES",
    "samples/public-31.jpg": "NE",
    "samples/public-32.jpg": "NE",
    "samples/public-37.png": "WE",
    "samples/public-72.jpg": "SE",
    "samples/public-73.jpg": "EE",
    "samples/public-76.jpg": "NE",
    "samples/public-84.png": "SE",
    "samples/public-96.png": "EE",
    "samples/public-99.jpg": "WS",
}

EXTRA = {
    "samples/public-13.jpg": "EE",
    "samples/public-15.png": "WS",
    "samples/public-16.png": "SS",
    "samples/public-20.png": "NE",
    "samples/public-21.png": "NS",
    "samples/public-26.png": "--",  # incomplete panel
    "samples/public-53.jpg": "NE",
    "cat-samples/public-51.jpg": "NS",
}


def _masked(frame, width):
    height = round(width * frame.height / frame.width)
    frame = frame.resize((width, height), Image.Resampling.BILINEAR)
    w = min(width, height * 16 / 9)
    h = w * 9 / 16
    rect = tuple(
        round(x) for x in ((width - w) / 2, (height - h) / 2, (width + w) / 2, (height + h) / 2)
    )
    frame = frame.crop(rect).resize((1440, 810), Image.Resampling.BILINEAR)
    public = Image.new("RGB", frame.size)
    rect = (360, 146, 1080, 664)
    public.paste(frame.crop(rect), rect[:2])
    stream = BytesIO()
    public.save(stream, format="JPEG", quality=94)
    stream.seek(0)
    with Image.open(stream) as compressed:
        return compressed.convert("RGB")


def _bench(folder, cases):
    keys = ("seat_wind", "round_wind")
    counts = Counter()
    times = []
    for name, expected in cases.items():
        with Image.open(folder / name) as source:
            frame = (
                source.convert("RGBA").convert("RGB") if source.mode == "P" else source.convert("RGB")
            )
        for width in (1440, 720, 960, 1280, 1920):
            sample = _masked(frame, width)
            start = perf_counter()
            result = read_winds(sample)
            times.append(1000 * (perf_counter() - start))
            label = "1440" if width == 1440 else "rescaled"
            for key, actual in zip(keys, expected, strict=True):
                value = result.get(key, "-")
                if value == actual:
                    state = "correct" if value != "-" else "rejected"
                else:
                    state = "missed" if value == "-" else "wrong"
                    print(f"{name} @ {width} {key} expected {actual}, got {value}")
                counts[label, key, state] += 1
    p95 = sorted(times)[(95 * len(times) - 1) // 100]
    print(f"{len(cases)} files, {len(times)} calls, median {median(times):.2f} ms, p95 {p95:.2f} ms")
    for label in ("1440", "rescaled"):
        for key in keys:
            states = ("correct", "missed", "wrong", "rejected")
            print(label, key, *(f"{state}={counts[label, key, state]}" for state in states))
            if counts[label, key, "wrong"] or not counts[label, key, "correct"]:
                raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    _bench(args.folder, CASES)
    if args.extra:
        _bench(args.folder, EXTRA)


if __name__ == "__main__":
    main()

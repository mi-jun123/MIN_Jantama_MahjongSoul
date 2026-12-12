"""Exercise the existing input regions of the local sidebar using public examples.

Run `python scripts/bench_prompts.py reports/vision-research`. Repeated
resolutions of one screenshot are not independent observations.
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
from quehun.prompts import read_offer_evidence, read_prompts  # noqa: E402
from quehun.rivers import read_rivers  # noqa: E402

CASES = {
    "reference.jpg": (["riichi"], None),
    "samples/public-32.jpg": (["chi"], {"seat": 3, "tile": "2p"}),
    "cat-samples/public-52.jpg": (["pon", "win"], {"seat": 1, "tile": "P"}),
    "samples/public-12.jpg": (["win"], None),  # three-player win protection only
    "samples/public-01.jpg": ([], None),  # replay with a glowing river effect
    "samples/public-09.jpg": ([], None),  # timer alone
    "samples/public-11.jpg": ([], None),  # after selecting riichi
    "samples/public-29.png": ([], None),  # bright table cloth
    "samples/public-31.jpg": ([], None),  # already declared
    "samples/public-99.jpg": ([], None),  # replay animation
    "cat-samples/public-01.jpg": ([], None),  # chii animation after calling
    "cat-samples/public-20.png": ([], None),
}

# Additional simulated variants only. The controls and timer come from
# different public examples. Neither the composites nor crops are saved.
ARROWS = {
    "samples/public-32.jpg": (475, 241, 507, 266),
    "cat-samples/public-52.jpg": (872, 215, 904, 239),
}


def _jpeg(image):
    data = BytesIO()
    image.save(data, format="JPEG", quality=94)
    data.seek(0)
    with Image.open(data) as jpeg:
        return jpeg.convert("RGB")


def _regions(image, width, bars):
    if bars:
        wide = Image.new("RGB", (round(image.width * 2.02 * 9 / 16), image.height), (42, 42, 44))
        wide.paste(image, ((wide.width - image.width) // 2, 0))
        image = wide
    height = round(width * image.height / image.width)
    screen = image.resize((width, height), Image.Resampling.BILINEAR)
    strip = screen.crop((0, round(height * 0.72), width, height))
    w = min(width, height * 16 / 9)
    h = w * 9 / 16
    bounds = (
        round((width - w) / 2),
        round((height - h) / 2),
        round((width + w) / 2),
        round((height + h) / 2),
    )
    table = screen.crop(bounds).resize((1440, 810), Image.Resampling.BILINEAR)
    mask = Image.new("RGB", table.size)
    for area in ((360, 146, 1080, 664), (504, 88, 936, 146)):
        mask.paste(table.crop(area), area[:2])
    return _jpeg(strip), _jpeg(mask)


def _single_clock(strip, clock, dx):
    width, height = strip.size
    board = min(width, round(height * 1200 / 189))
    left = (width - board) // 2
    resized = strip.crop((left, 0, left + board, height)).resize((1200, 189))
    resized.paste(clock, (891, 0))
    shifted = Image.new("RGB", resized.size, (40, 40, 42))
    shifted.paste(resized, (dx, 4 if dx > 0 else -4))
    frame = strip.copy()
    frame.paste(shifted.resize((board, height)), (left, 0))
    return _jpeg(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    results = Counter()
    times = {"buttons": [], "offer": [], "simulated gold": [], "simulated missing arrow": []}
    with Image.open(args.folder / "samples/public-09.jpg") as raw:
        timer_strip, _ = _regions(raw.convert("RGB"), 1200, False)
        clock = timer_strip.resize((1200, 189)).crop((891, 0, 1100, 75))

    def check(kind, expected, function, *inputs):
        start = perf_counter()
        output = function(*inputs)
        times[kind].append(1000 * (perf_counter() - start))
        if output == expected:
            results[kind, "hit" if expected else "absent"] += 1
        else:
            results[kind, "wrong" if output else "miss"] += 1
            print(f"{name} {width=} {bars=} {kind} {expected=} {output=}")

    def evidence(image, rows):
        strong, weak = read_offer_evidence(image, rows)
        if strong or weak:
            return strong, weak
        return None

    for name, expected in CASES.items():
        with Image.open(args.folder / name) as raw:
            image = raw.convert("RGB")
        for width in (720, 960, 1200, 1280, 1440, 1920):
            for bars in (False, True):
                strip, table = _regions(image, width, bars)
                rivers, _ = read_rivers(table)
                buttons, target = expected
                check("buttons", buttons, read_prompts, strip)
                check("offer", (target, None) if target else None, evidence, table, rivers)
                if buttons:
                    shifted = _single_clock(strip, clock, 18 if bars else -18)
                    check("simulated gold", buttons, read_prompts, shifted)
                if name in ARROWS:
                    table.paste("black", ARROWS[name])
                    rows, _ = read_rivers(table)
                    check("simulated missing arrow", (None, target), evidence, table, rows)
    for kind, values in times.items():
        counts = {k: results[kind, k] for k in ("hit", "absent", "miss", "wrong")}
        p95 = sorted(values)[(95 * len(values) - 1) // 100]
        print(f"{kind} {counts}, median {median(values):.2f} ms, p95 {p95:.2f} ms excluding river read")
    if any(results[kind, "wrong"] or not results[kind, "hit"] for kind in times):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

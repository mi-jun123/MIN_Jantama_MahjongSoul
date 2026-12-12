"""Derive local hand-recognition features from a pinned public tile chart."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.faces import FEATURE_FILE, LABELS, features  # noqa: E402
from quehun.mortal.artifacts import model_dir  # noqa: E402

CHART_URL = "https://pbs.twimg.com/media/F40uMu3aAAAZuYZ.jpg"
CHART_SHA256 = "6e822bda5ad0e1420ee896a011cd226381866da4b32f0a3c4f3b8cd7813a98b7"
STANDARD_URL = (
    "https://raw.githubusercontent.com/toki-2004/MahjongHelper/"
    "9448b0eee7b90948e518d0bbf2c9e4d0e47be2f5/" + quote("template_packs/雀魂默认/templates/")
)
STANDARD_SHA256 = "e317fb19e346926566e0a3fad98aa73f55f3776a71f2dfaa3874a07f569d71d8"


def _fetch(url):
    with urlopen(url, timeout=15) as response:
        return response.read(1_000_000)


def standard(folder):
    if folder:
        images = [(folder / f"{i}.png").read_bytes() for i in range(37)]
    else:
        with ThreadPoolExecutor(5) as pool:
            images = list(pool.map(_fetch, (f"{STANDARD_URL}{i}.png" for i in range(37))))
    if sha256(b"".join(images)).hexdigest() != STANDARD_SHA256:
        raise ValueError("默认牌面参考文件与已验证版本不一致")
    names = [f"{n}{s}" for s in "msp" for n in range(1, 10)] + list("ESWNCFP") + ["5mr", "5sr", "5pr"]
    tiles = {
        name: Image.open(BytesIO(raw)).convert("RGB") for name, raw in zip(names, images, strict=True)
    }
    return features([tiles[label].crop((1, 1, 95, 140)) for label in LABELS])


def feline(data):
    if sha256(data).hexdigest() != CHART_SHA256:
        raise ValueError("牌面参考图与已验证版本不一致")
    image = Image.open(BytesIO(data)).convert("RGB")
    tiles = {}
    for y, suit in zip((167, 275.5, 384, 492.5), "smpz", strict=True):
        for n in range(7 if suit == "z" else 10):
            x = round(94 + n * 66.62)
            name = "ESWNPFC"[n] if suit == "z" else (f"{n}{suit}" if n else f"5{suit}r")
            tiles[name] = image.crop((x + 1, round(y + 5), x + 49, round(y + 79)))
    return features([tiles[label] for label in LABELS])


def main():
    parser = argparse.ArgumentParser(description="制作本机默认和猫咪牌面识别特征")
    parser.add_argument("--chart", type=Path)
    parser.add_argument("--standard-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="只检查已安装的特征，不联网")
    args = parser.parse_args()
    directory = model_dir()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / FEATURE_FILE
    if args.check:
        from quehun.faces import references
        from quehun.vision import _session

        _session()
        ready = references()
        if ready is None or len(ready) < 2:
            raise SystemExit("缺少默认或猫咪牌面特征。")
        print("识别模型及两套牌面特征可用。")
        return
    profiles = {}
    if destination.exists():
        try:
            with np.load(destination, allow_pickle=False) as existing:
                for name, vector in zip(existing["names"], existing["vectors"], strict=True):
                    if (
                        name in ("standard", "feline")
                        and vector.shape == (37, 451)
                        and np.isfinite(vector).all()
                    ):
                        profiles[str(name)] = vector
        except (OSError, KeyError, ValueError):
            profiles.clear()
    for name, build in (
        ("feline", lambda: feline(args.chart.read_bytes() if args.chart else _fetch(CHART_URL))),
        ("standard", lambda: standard(args.standard_dir)),
    ):
        if name in profiles and not (args.chart if name == "feline" else args.standard_dir):
            continue
        try:
            profiles[name] = build()
        except (OSError, ValueError) as exc:
            print(f"{name} 识别特征未能更新。{exc}", file=sys.stderr)
    if profiles:
        tmp = destination.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, names=list(profiles), vectors=np.stack(list(profiles.values())))
        tmp.replace(destination)
        print(f"本机已准备 {len(profiles)} 套牌面特征，每套 {len(LABELS)} 种。")
    if len(profiles) < 2:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

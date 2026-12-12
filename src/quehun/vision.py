"""Ephemeral recognition of one upright row of Mahjong Soul tiles.

Only the browser-selected hand band reaches this module. No screen grabbing,
client connection or persistent image cache is needed.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from statistics import median

MODEL_SHA256 = "fffd6d29aacf850526a4411b68b4e7c4a96957ee2f00f9076982b30dfde78c07"
MAX_BYTES = 2_000_000
HONORS = {"tou": "E", "nan": "S", "sha": "W", "pe": "N", "haku": "P", "hatsu": "F", "chun": "C"}


@dataclass(frozen=True)
class Reading:
    tiles: list[str]
    issue: str = ""
    detected_melds: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)


class VisionUnavailable(Exception):
    pass


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as rt
    from mahjong_detector.predict import model_path

    weights = model_path.read_bytes()
    if sha256(weights).hexdigest() != MODEL_SHA256:
        raise VisionUnavailable("牌面识别模型校验失败。请重新安装识别依赖，或改用手动录入。")
    options = rt.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return rt.InferenceSession(weights, sess_options=options, providers=["CPUExecutionProvider"])


def _red(image, box, face: str) -> bool:
    """The detector is grayscale. A regular five has red ink too."""
    import numpy as np

    region = np.asarray(image.crop((box.x1, box.y1, box.x2, box.y2)), dtype=np.int16)
    # Normal 5m has a red 萬 below a black numeral. A selection overlay
    # may tint even the white background red, so preserve dark ink as evidence.
    if face == "5m":
        region = region[: int(len(region) * 0.42)]
        if (region.max(axis=2) < 110).mean() > 0.045:
            return False
    r, g, b = region.transpose(2, 0, 1)
    return bool(((r > g + 35) & (r > b + 35)).mean() > {"5m": 0.065, "5p": 0.14, "5s": 0.13}[face])


def _read_row(image, boxes, names) -> Reading:
    def height(b):
        return b.y2 - b.y1

    def width(b):
        return b.x2 - b.x1

    def center(b):
        return (b.x1 + b.x2) / 2

    # Prefer large upright faces. Smaller, sideways calls or river tiles do
    # not belong to this row. Hovered tiles can sit slightly above the rest.
    boxes = [
        b
        for b in boxes
        if height(b) >= max(22, image.width * 0.025) and 0.42 <= width(b) / height(b) <= 0.93
    ]
    if not boxes:
        return Reading([], "等待手牌出现。请确认共享的是雀魂标签页，预览中应能看清整排手牌。")
    rows = []
    for anchor in boxes:
        row = [
            b
            for b in boxes
            if 0.78 <= height(b) / height(anchor) <= 1.28
            and abs(b.y2 - anchor.y2) < height(anchor) * 0.42
        ]
        rows.append(row)
    row = max(
        rows,
        key=lambda group: (
            len(group) * median(height(b) for b in group) ** 2,
            median(b.y2 for b in group),
        ),
    )
    row.sort(key=center)
    step = median(width(b) for b in row)
    # A gap can separate the drawn tile. Open calls on the right are much
    # smaller or separated by several tile widths, with a different pitch.
    for i in range(1, len(row)):
        if center(row[i]) - center(row[i - 1]) > 1.85 * step:
            if i in (1, 2, 4, 5, 7, 8, 10, 11) and all(
                height(b) < 0.88 * median(height(x) for x in row[:i]) for b in row[i:]
            ):
                row = row[:i]
                break
            return Reading([], "手牌之间有缺口，请移开鼠标，或手动校正漏识别的牌。")

    tiles = []
    for box in row:
        name = names[box.class_id]
        face = HONORS.get(name, name)
        if face in ("5m", "5p", "5s") and _red(image, box, face):
            face += "r"
        tiles.append(face)
    if min(b.confidence for b in row) < 0.68:
        return Reading(tiles, "部分牌面看不清，暂停推荐。请用默认牌面，或手动校正。")
    if any(not 0.72 * step <= width(b) <= 1.32 * step for b in row):
        return Reading(tiles, "牌面大小不一致，请把识别范围调到自己的手牌。")
    if any(center(b) - center(a) < 0.70 * step for a, b in zip(row, row[1:], strict=False)):
        return Reading(tiles, "检测到重叠的牌面，请等画面稳定。")
    if any(b.y1 <= 0 or b.x1 <= 0 or b.x2 >= image.width or b.y2 >= image.height for b in row):
        return Reading(tiles, "有牌面超出预览边界，请扩大识别范围。")
    return Reading(tiles)


def recognize(data: bytes) -> Reading:
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("图像为空或过大，请调整识别区域。")
    try:
        from mahjong_detector.predict import CLASS_NAMES, create_input_tensor, postprocess
        from mahjong_detector.preprocess import preprocess_image
        from PIL import Image
    except ImportError as exc:
        raise VisionUnavailable("未安装图像识别依赖，请运行 setup.cmd，或使用手动录入。") from exc
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as original:
            if not 40 <= original.height <= 1080 or not 160 <= original.width <= 2048:
                raise ValueError("请提供清晰的横向手牌区域。")
            image = original.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取手牌画面，请使用 PNG 或 JPEG。") from exc

    from .faces import fast_read

    if tiles := fast_read(image):
        reading = Reading(tiles)
    else:
        session = _session()
        resized, padding = preprocess_image(image)
        raw = session.run(["output0"], {"images": create_input_tensor(resized)})[0][0]
        boxes = postprocess(raw, padding, len(CLASS_NAMES), conf_threshold=0.36)
        reading = _read_row(image, boxes, CLASS_NAMES)
    # Fixed sets, if visible, are separate evidence. Never append them to
    # the ordered upright tiles or apply them to an unconfirmed frame.
    if reading.issue or not reading.tiles:
        return reading
    from .prompts import read_prompts

    melds = []
    if len(reading.tiles) in (1, 2, 4, 5, 7, 8, 10, 11):
        from .melds import read_melds

        melds = read_melds(image, len(reading.tiles))
    return Reading(reading.tiles, detected_melds=melds, prompts=read_prompts(image))

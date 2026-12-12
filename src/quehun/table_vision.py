"""Scan the masked public tabletop regions, without retaining any per-user state."""

from io import BytesIO
from time import perf_counter

from .context import TableContext
from .hand import validate_observation
from .vision import MAX_BYTES, VisionUnavailable


def inspect_table(data: bytes) -> dict:
    started = perf_counter()
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("桌面图像为空或过大。")
    try:
        from PIL import Image

        from .faces import references
        from .indicators import read_indicators
        from .prompts import read_offer_evidence
        from .riichi_marks import read_riichi_marks
        from .rivers import read_river_slots
        from .scoreboard import read_scoreboard
        from .winds import read_winds
    except ImportError as exc:
        raise VisionUnavailable("未安装桌面识别依赖，请运行 setup.cmd 或手动校正。") from exc
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as raw:
            if raw.size != (1440, 810):
                raise ValueError("请使用侧栏发送已遮罩的 1440×810 桌面区域。")
            # Never supply the rest of a frame to a table classifier, even
            # if the caller accidentally sends a whole screenshot.
            image = Image.new("RGB", raw.size)
            for region in ((0, 0, 288, 162), (360, 146, 1080, 664), (504, 88, 936, 146)):
                image.paste(raw.crop(region).convert("RGB"), region[:2])
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("桌面图像无效。") from exc
    if references() is None:
        raise VisionUnavailable("请先安装识别特征或手动补录桌况。")

    rivers, horizontal, slots = read_river_slots(image)
    marks = read_riichi_marks(image)
    context = TableContext(
        indicators=read_indicators(image),
        rivers=rivers,
        riichi=[a or b for a, b in zip(marks, horizontal, strict=True)],
        **read_winds(image),
        **read_scoreboard(image),
    )
    note = "只计入认出的河牌，立直请核对。"
    try:
        validate_observation([], context)
    except ValueError:
        context.rivers = [[], [], [], []]
        context.riichi = marks
        slots = None
        note = "可见牌数量冲突，已忽略牌河。"
    usable = context.observed
    response = {
        "context": context.model_dump(exclude_none=True) if usable else None,
        "note": note if usable else "未确认桌况，当前只用手牌。",
    }
    if usable and slots is not None:
        response["river_slots"] = slots
    if any(context.rivers[1:]):
        offer, glow = read_offer_evidence(image, context.rivers)
        if offer:
            response["offer"] = offer
        elif glow:
            response["glow"] = glow
    response["ms"] = round((perf_counter() - started) * 1000, 1)
    return response

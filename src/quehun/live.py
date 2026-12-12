"""Local, stateless recommendation API for a user-selected tab or manual correction."""

from time import perf_counter

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .context import TableContext
from .hand import analyze_hand, validate_observation, validate_waiting_hand
from .vision import MAX_BYTES, Reading, VisionUnavailable, recognize

router = APIRouter(prefix="/api/live")


class Hand(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    hand: list[str] = Field(min_length=1, max_length=14)
    previous: list[str] | None = Field(default=None, max_length=14)
    context: TableContext | None = None


def evaluate(
    reading: Reading,
    started: float,
    previous: list[str] | None = None,
    context: TableContext | None = None,
) -> dict:
    hand = reading.tiles
    reply = {
        "status": "waiting",
        "hand": hand,
        "candidates": [],
        "call_limits": [],
        "context_used": False,
        "note": "",
        "message": "",
    }
    if reading.issue:
        reply.update(status="checking", message=reading.issue)
    else:
        try:
            if len(hand) in (1, 4, 7, 10, 13):
                validate_waiting_hand(hand)
                reply["message"] = f"已识别 {len(hand)} 张，等待摸牌或鸣牌。"
            else:
                reply.update(analyze_hand(hand, previous=previous, context=context))
                reply["message"] = {
                    "complete": "手牌已成和牌形，请核对桌面提示。",
                    "checking": "本人已立直，暂停切牌建议。"
                    if context and context.riichi[0]
                    else "未找到可打的立牌，请核对前后手牌。",
                    "ready": "请核对手牌和当前可打的牌。",
                }[reply["status"]]
        except ValueError as exc:
            reply.update(status="checking", message=str(exc))
    if reading.detected_melds and reply["status"] != "checking":
        # A bad meld reading must never invalidate an otherwise sound hand.
        # The browser chooses whether to include it in a subsequent decision.
        try:
            melds = reading.detected_melds
            validate_observation(hand, TableContext(melds=melds))
        except ValueError:
            pass
        else:
            reply["detected_melds"] = melds
    reply["ms"] = round((perf_counter() - started) * 1000, 1)
    return reply


@router.post("/hand")
def hand(entry: Hand):
    return evaluate(Reading(entry.hand), perf_counter(), entry.previous, entry.context)


def _frame(data: bytes):
    started = perf_counter()
    try:
        reading = recognize(data)
    except VisionUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return evaluate(reading, started)


async def _upload(request: Request) -> bytes:
    if request.headers.get("content-type", "").split(";", 1)[0] not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "请提交识别区域的 JPEG 或 PNG。")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "手牌图像过大，请调小识别范围。")
        body.extend(chunk)
    return bytes(body)


@router.post("/frame")
async def frame(request: Request):
    return await run_in_threadpool(_frame, await _upload(request))


@router.post("/table")
async def table(request: Request):
    from .table_vision import inspect_table

    try:
        return await run_in_threadpool(inspect_table, await _upload(request))
    except VisionUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

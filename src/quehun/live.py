"""Local, stateless recommendation API for a user-selected tab or manual correction."""

from time import perf_counter
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from . import live_mortal
from .call_plan import plan_calls
from .calls import advise_call, analyze_discard
from .context import TableContext
from .hand import validate_observation, validate_waiting_hand
from .reach import advise_riichi
from .vision import MAX_BYTES, Reading, VisionUnavailable, recognize

router = APIRouter(prefix="/api/live")


class Hand(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    hand: list[str] = Field(min_length=1, max_length=14)
    previous: list[str] | None = Field(default=None, max_length=14)
    context: TableContext | None = None


class Plan(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    hand: list[str] = Field(min_length=1, max_length=13)
    context: TableContext | None = None


class Call(Plan):
    seat: int = Field(ge=1, le=3)
    offered: str = Field(pattern=r"^(?:[1-9][mps]|5[mps]r|[ESWNPFC])$")
    in_river: bool = False
    available: list[Literal["chi", "pon", "win"]] | None = Field(
        default=None, min_length=1, max_length=3
    )


class ModelDiscard(Hand):
    kind: Literal["discard"]
    drawn: str | None = None
    available: list[Literal["riichi", "win"]] = Field(default_factory=list, max_length=2)


class ModelCall(Call):
    kind: Literal["call"]
    available: list[Literal["chi", "pon", "win"]] = Field(min_length=1, max_length=3)


@router.get("/mortal")
def model_status():
    return live_mortal.available()


@router.post("/mortal")
def model_decision(entry: Annotated[ModelDiscard | ModelCall, Field(discriminator="kind")]):
    try:
        return live_mortal.decide(entry)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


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
                reply.update(analyze_discard(hand, previous, context))
                reply["message"] = {
                    "complete": "手牌已成和牌形，请核对桌面提示。",
                    "checking": "本人已立直，暂停切牌建议。"
                    if context and context.riichi[0]
                    else "未找到可打的立牌，请核对前后手牌。",
                    "ready": "请核对手牌和当前可打的牌。",
                }[reply["status"]]
        except ValueError as exc:
            reply.update(status="checking", message=str(exc))
    if reading.prompts and reply["status"] != "checking":
        reply["prompts"] = reading.prompts
        if "win" in reading.prompts and reply["status"] == "ready":
            reply.update(status="checking", candidates=[], message="画面中有和牌提示，先核对和牌。")
    if reply["status"] == "ready" and "win" not in reading.prompts:
        reach = advise_riichi(hand, reply["candidates"][0], context)
        if reach:
            reply["riichi_advice"] = reach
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


@router.post("/plan")
def plan(entry: Plan):
    """Evaluate possible future calls without assuming any opponent has discarded."""
    started = perf_counter()
    try:
        result = plan_calls(entry.hand, entry.context)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {**result, "ms": round(1000 * (perf_counter() - started), 1)}


@router.post("/call")
def call(entry: Call):
    """Analyse one offered discard. No history survives this request."""
    started = perf_counter()
    context = entry.context
    try:
        validate_waiting_hand(entry.hand)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if entry.in_river:
        if not context or context.rivers[entry.seat][-1:] != [entry.offered]:
            raise HTTPException(422, "来牌与该家最后读到的舍牌不符，请重新核对。")
        context = context.model_copy(deep=True)
        context.rivers[entry.seat].pop()
    available = None if entry.available is None else set(entry.available)
    if available and "win" in available:
        # A higher-priority win prompt must never turn into a pass, even
        # when the visible hand or the last discard is incomplete.
        advice = {
            "action": "check",
            "offered": entry.offered,
            "seat": entry.seat,
            "consumed": [],
            "discard": None,
            "reason": "有和牌提示，请先核对荣和。",
        }
    else:
        try:
            advice = advise_call(entry.hand, entry.offered, entry.seat, context, available=available)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    return {"advice": advice, "ms": round(1000 * (perf_counter() - started), 1)}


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

"""Loopback-only practice API. The browser never receives a seed or the full round log."""

import mimetypes
import secrets
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse

from .coach import Coach
from .game import Game
from .live import router as live_router
from .ranking import GOLD_SOUTH


class NewGame(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rank: Literal["雀杰", "雀豪"] = "雀杰"
    stars: int = Field(default=1, ge=1, le=3)
    seat: int = Field(default=0, ge=-1, le=3)
    engine: Literal["auto", "rules"] = "auto"


class Advance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: int = Field(ge=0)


class Play(Advance):
    index: int = Field(ge=0)


class Session:
    def __init__(self, config: NewGame):
        self.id = secrets.token_urlsafe(18)
        self.lock = Lock()
        self.coach = Coach(config.engine)
        self.rank = config.rank
        self.stars = config.stars
        self.seat = config.seat
        human = config.seat if config.seat >= 0 else secrets.randbelow(4)
        self.game = Game(secrets.randbits(64), self.coach.choose, human=human)
        self.state = self.snapshot(0)

    def snapshot(self, version: int) -> dict:
        view = self.game.view()
        advice = self.coach.advise(self.game.obs) if self.game.obs is not None else None
        pt = None
        if self.game.phase == "game_end":
            scores = [p["score"] for p in view["players"]]
            pt = GOLD_SOUTH[self.rank, self.stars].points(scores, self.game.human)
        # Keep the human at the bottom of the table, without changing the
        # original seat order used by scoring and tie-breaks.
        human = self.game.human
        order = [(human + offset) % 4 for offset in range(4)]
        view["players"] = [
            {**view["players"][s], "seat": relative, "start_seat": s} for relative, s in enumerate(order)
        ]
        view["dealer"] = (view["dealer"] - human) % 4
        if last := view["last_discard"]:
            last["seat"] = (last["seat"] - human) % 4
        if result := view["result"]:
            result["deltas"] = [result["deltas"][s] for s in order]
        return {
            **view,
            "id": self.id,
            "version": version,
            "rank": self.rank,
            "seat": self.seat,
            "stars": self.stars,
            "engine": advice["source"] if advice else self.coach.name,
            "engine_mode": self.coach.mode,
            "notice": self.coach.notice,
            "advice": advice,
            "pt": pt,
        }

    def advance(self, move: Advance) -> dict:
        # Check and apply under the same lock. Requests from a double click or a
        # second tab cannot play an index against a different set of legal moves.
        with self.lock:
            if move.version != self.state["version"]:
                raise HTTPException(409, "牌局已更新，请重新选择。")
            if isinstance(move, Play):
                if self.game.phase != "playing" or move.index >= len(self.state["actions"]):
                    raise HTTPException(422, "当前局面没有这个动作。")
            elif self.game.phase != "round_end":
                raise HTTPException(422, "当前不能进入下一局。")

            # The native step may succeed before rendering or inference fails.
            # Commit the new state only after the entire snapshot is available.
            before = self.game.fork()
            notice = self.coach.notice
            if self.coach.model is not None:
                self.coach.notice = None
            try:
                if isinstance(move, Play):
                    self.game.play(move.index)
                else:
                    self.game.next_round()
                self.state = self.snapshot(move.version + 1)
            finally:
                if self.state["version"] == move.version:
                    self.game = before
                    self.coach.notice = notice
            return self.state


def create_app() -> FastAPI:
    # Windows can register .js as text/plain. ES modules require a JavaScript MIME type.
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    mimetypes.add_type("image/svg+xml", ".svg")
    app = FastAPI(title="MIN Jantama", docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(live_router)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])
    store: OrderedDict[str, Session] = OrderedDict()
    lock = Lock()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin is not None and origin != f"{request.url.scheme}://{request.headers.get('host')}":
                return JSONResponse({"detail": "只允许本地牌桌操作。"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    def session(game_id: str) -> Session:
        with lock:
            if game_id not in store:
                raise HTTPException(404, "牌局已结束或服务已重启。")
            store.move_to_end(game_id)
            return store[game_id]

    @app.get("/api/health")
    def health():
        return {"service": "min-jantama"}

    @app.post("/api/games")
    def create(config: NewGame):
        game = Session(config)
        with lock:
            store[game.id] = game
            if len(store) > 32:
                store.popitem(last=False)
        return game.state

    @app.get("/api/games/{game_id}")
    def read(game_id: str):
        return session(game_id).state

    @app.post("/api/games/{game_id}/play")
    def play(game_id: str, move: Play):
        return session(game_id).advance(move)

    @app.post("/api/games/{game_id}/next")
    def next_round(game_id: str, move: Advance):
        return session(game_id).advance(move)

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True), name="web")
    return app


app = create_app()

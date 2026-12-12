"""Run with python -m quehun from a local installation."""

import argparse
import asyncio
import json
from http.client import HTTPConnection, HTTPException
from webbrowser import open_new_tab

import uvicorn

from .server import app


def running(port: int) -> bool:
    """Reuse an existing local game server when the launcher is clicked twice."""
    conn = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/api/health")
        response = conn.getresponse()
        return response.status == 200 and json.loads(response.read(256)) == {"service": "min-jantama"}
    except (OSError, ValueError, HTTPException):
        return False
    finally:
        conn.close()


class BrowserServer(uvicorn.Server):
    home = "/"

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        if self.started:
            await asyncio.to_thread(open_new_tab, f"http://127.0.0.1:{self.config.port}{self.home}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MIN Jantama 本地对练")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="启动后打开本地牌桌")
    parser.add_argument("--live", action="store_true", help="打开实战侧栏，需自行选择共享的雀魂标签页")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口必须在 1–65535 之间")
    home = "/live.html" if args.live else "/"
    if (args.open or args.live) and running(args.port):
        open_new_tab(f"http://127.0.0.1:{args.port}{home}")
        return
    config = uvicorn.Config(app, host="127.0.0.1", port=args.port, access_log=False)
    if args.open or args.live:
        server = BrowserServer(config)
        server.home = home
    else:
        server = uvicorn.Server(config)
    server.run()


if __name__ == "__main__":
    main()

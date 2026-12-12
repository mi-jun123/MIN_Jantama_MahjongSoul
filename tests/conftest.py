"""Isolated browser and deterministic local server for UI regression tests."""

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from quehun import server


@pytest.fixture(scope="module")
def browser():
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as manager:
        # Playwright's bundled Chromium, or an existing desktop Chrome/Edge.
        channels = [None, "chrome", "msedge"]
        if Path(manager.chromium.executable_path).is_file():
            channels.insert(1, "chromium")
        for channel in channels:
            try:
                instance = manager.chromium.launch(headless=True, channel=channel)
                break
            except pw.Error as exc:
                if "executable" not in str(exc).lower() or "doesn't exist" not in str(exc).lower():
                    if "distribution" not in str(exc).lower() or "not found" not in str(exc).lower():
                        raise
        else:
            pytest.skip("Install a browser with python -m playwright install chromium")
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture(scope="module")
def base_url():
    with pytest.MonkeyPatch.context() as patch, socket.socket() as listener:
        actual_game = server.Game

        def fixed_game(_seed, choose, human=0):
            return actual_game(42, choose, human=human)

        patch.setattr(server, "Game", fixed_game)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        config = uvicorn.Config(
            server.create_app(), host="127.0.0.1", port=port, log_level="error", access_log=False
        )
        service = uvicorn.Server(config)
        thread = threading.Thread(target=service.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not service.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    pytest.fail("The local practice server failed to start")
                time.sleep(0.02)
            yield f"http://127.0.0.1:{port}/"
        finally:
            service.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()

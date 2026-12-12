from unittest.mock import patch

from quehun import __main__ as cli


def test_reopen_same_service(monkeypatch):
    monkeypatch.setattr(cli, "running", lambda port: port == 8765)
    monkeypatch.setattr("sys.argv", ["quehun", "--open"])
    with patch.object(cli, "open_new_tab") as tab, patch.object(cli.BrowserServer, "run") as server:
        cli.main()
    tab.assert_called_once_with("http://127.0.0.1:8765/")
    server.assert_not_called()


def test_terminal_mode_never_opens_browser(monkeypatch):
    monkeypatch.setattr("sys.argv", ["quehun", "--port", "8767"])
    with patch.object(cli, "open_new_tab") as tab, patch.object(cli.uvicorn.Server, "run") as run:
        cli.main()
    tab.assert_not_called()
    run.assert_called_once()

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


def test_side_panel_reuses_running_port(monkeypatch):
    monkeypatch.setattr(cli, "running", lambda port: port == 8778)
    monkeypatch.setattr("sys.argv", ["quehun", "--port", "8778", "--live"])
    with patch.object(cli, "open_new_tab") as tab, patch.object(cli.BrowserServer, "run") as server:
        cli.main()
    tab.assert_called_once_with("http://127.0.0.1:8778/live.html")
    server.assert_not_called()


def test_live_on_new_server(monkeypatch):
    monkeypatch.setattr(cli, "running", lambda port: False)
    monkeypatch.setattr("sys.argv", ["quehun", "--live"])
    with patch.object(cli.BrowserServer, "run", autospec=True) as server:
        cli.main()
    service = server.call_args.args[0]
    assert service.home == "/live.html"
    assert service.config.host == "127.0.0.1"

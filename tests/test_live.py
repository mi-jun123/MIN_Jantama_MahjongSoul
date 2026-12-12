"""Checks for the stateless loopback endpoints used by the floating panel."""

from time import perf_counter

import pytest
from fastapi.testclient import TestClient

from quehun import live, server, vision
from quehun.vision import Reading

HAND = "1m 3m 4m 7m 9m 1p 3p 4p 9p 5sr 8s 9s P E".split()


@pytest.fixture
def client():
    with TestClient(server.create_app(), base_url="http://127.0.0.1") as http:
        yield http


def test_panel_and_manual_state_transitions(client):
    for path in ("live.html", "live.js", "live-source.js", "live.css", "field.html"):
        assert client.get("/" + path).is_success
    response = client.post("/api/live/hand", json={"hand": HAND})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    result = response.json()
    assert result["status"] == "ready"
    assert result["hand"] == HAND
    assert 1 <= len(result["candidates"]) <= 3
    for candidate in result["candidates"]:
        assert candidate["tile"] == HAND[candidate["index"]]
    # Never return a stale action after an incomplete frame or a winning shape.
    for tiles, expected in (
        (HAND[:-1], "waiting"),
        (HAND[:12], "checking"),
        (["1p"] * 5, "checking"),
        (["1p", "1p"], "complete"),
        (["1p", "2p", "3p", "C"], "waiting"),
    ):
        result = client.post("/api/live/hand", json={"hand": tiles}).json()
        assert result["status"] == expected
        assert result["candidates"] == []


def test_untrusted_or_invalid_frame_never_used(client, monkeypatch):
    def forbidden(*args):
        pytest.fail("Invalid frame reached the detector")

    monkeypatch.setattr(live, "recognize", forbidden)
    url = "/api/live/frame"
    jpeg = {"Content-Type": "image/jpeg"}
    resp = client.post(url, content=b"no", headers={**jpeg, "Origin": "https://example.org"})
    assert resp.status_code == 403
    assert client.post(url, json={"stuff": "not an image"}).status_code == 415
    assert client.post(url, content=b"X" * (vision.MAX_BYTES + 1), headers=jpeg).status_code == 413
    for hand in ([], [123], ["E"] * 15, None):
        assert client.post("/api/live/hand", json={"hand": hand}).status_code == 422
    assert client.post("/api/live/hand", json={"hand": HAND, "save": True}).status_code == 422


def test_advice_is_suppressed_on_unreliable_reads_and_missing_model(client, monkeypatch):
    warning = "牌面不明确"
    assert not live.evaluate(Reading(HAND, warning), perf_counter())["candidates"]
    url = "/api/live/frame"
    headers = {"Content-Type": "image/png"}
    monkeypatch.setattr(live, "recognize", lambda img: Reading(HAND, warning))
    response = client.post(url, content=b"frame", headers=headers).json()
    assert response["status"] == "checking" and response["message"] == warning
    assert not response["candidates"]

    def missing(data):
        raise vision.VisionUnavailable("未安装识别模型")

    monkeypatch.setattr(live, "recognize", missing)
    assert client.post(url, content=b"x", headers=headers).status_code == 503
    assert client.post("/api/live/hand", json={"hand": HAND}).json()["status"] == "ready"


def test_frame_returns_same_result_as_manual_without_game_session(monkeypatch, client):
    monkeypatch.setattr(live, "recognize", lambda img: Reading(HAND))
    monkeypatch.setattr(server, "Session", lambda *a: pytest.fail("A camera frame created a game"))
    result = client.post("/api/live/frame", content=b"picture", headers={"Content-Type": "image/jpeg"})
    assert result.is_success
    panel = result.json()
    manual = client.post("/api/live/hand", json={"hand": HAND}).json()
    assert panel.pop("ms") >= 0
    manual.pop("ms")
    assert panel == manual and "id" not in panel and "image" not in panel


def test_previous_hand_only_applies_to_this_request(client):
    current = "1m 3m 6m 8m 9m 3p 6p 6s 8s F F".split()
    result = client.post("/api/live/hand", json={"hand": current, "previous": [*current, "4p", "5p"]})
    assert result.status_code == 200
    assert result.json()["call_limits"] == ["3p", "6p"]
    assert result.json()["candidates"][0]["tile"] == "9m"
    fresh = client.post("/api/live/hand", json={"hand": current}).json()
    assert fresh["call_limits"] == []
    assert fresh["candidates"][0]["tile"] == "3p"


def test_melds_are_observations_until_explicitly_counted(client, monkeypatch):
    hand = "1m 2m 3m 9m 2p 3p 4p 3s 4s 5s E".split()
    observed = ["9m"] * 3
    monkeypatch.setattr(live, "recognize", lambda _: Reading(hand, detected_melds=observed))
    raw = client.post(
        "/api/live/frame", content=b"picture", headers={"Content-Type": "image/jpeg"}
    ).json()
    assert raw["detected_melds"] == observed and not raw["context_used"]
    assert raw["hand"] == hand and raw["candidates"][0]["tile"] == "E"
    with_meld = client.post(
        "/api/live/hand", json={"hand": hand, "context": {"melds": raw["detected_melds"]}}
    ).json()
    assert with_meld["context_used"] and with_meld["candidates"][0]["tile"] == "9m"
    assert "detected_melds" not in with_meld


@pytest.mark.parametrize("bad", [["N", "N", "E"], ["?"], ["N"] * 3, ["C"] * 3 + ["F"] * 3])
def test_inconsistent_melds_are_dropped_without_polluting_waiting_hand(bad):
    hand = "1m 3m 4m 5m 7m 1p 4p 3s N N".split()
    reply = live.evaluate(Reading(hand, detected_melds=bad), perf_counter())
    assert reply["status"] == "waiting"
    assert reply["hand"] == hand and "detected_melds" not in reply
    assert not reply["candidates"]

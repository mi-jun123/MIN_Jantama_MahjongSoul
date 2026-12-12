"""Manual correction, duplicate discard accounting and action safety."""

from time import perf_counter

import pytest
from fastapi.testclient import TestClient

from quehun import live, server
from quehun.vision import Reading

PON = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p C C 9m".split()
CHI = "2m 3m 4m 2p 3p 4p 2s 3s 4p 4p 3m 4m E".split()
BASE = {"hand": PON, "offered": "C", "seat": 1}


@pytest.fixture
def client():
    with TestClient(server.create_app(), base_url="http://127.0.0.1") as http:
        yield http


def test_one_offered_tile_and_win_precedence(client):
    path = "/api/live/call"
    clean = client.post(
        path, json={**BASE, "available": ["pon"], "context": {"rivers": [[], ["C"], [], []]}}
    )
    assert clean.is_success and clean.headers["cache-control"] == "no-store"
    table = {"rivers": [[], ["C", "C"], [], []]}
    with_offer = client.post(path, json={**BASE, "context": table, "in_river": True})
    assert with_offer.json()["advice"] == clean.json()["advice"]
    assert clean.json()["advice"]["action"] == "pon"
    assert clean.json()["advice"]["discard"] == "9m"
    counted_twice = client.post(path, json={**BASE, "context": table})
    assert counted_twice.json()["advice"]["action"] == "check"
    check = client.post(path, json={**BASE, "available": ["pon", "win"]}).json()["advice"]
    assert check["action"] == "check" and "荣和" in check["reason"]
    assert not check["consumed"] and not check["discard"]
    blocked = live.evaluate(Reading([*PON, "E"], prompts=["win"]), perf_counter())
    assert blocked["status"] == "checking" and not blocked["candidates"]
    assert "riichi_advice" not in blocked
    assert client.post(path, json=BASE, headers={"Origin": "https://example.org"}).status_code == 403


@pytest.mark.parametrize(
    "bad",
    [
        {"seat": 0},
        {"seat": True},
        {"seat": 4},
        {"available": []},
        {"available": ["kan"]},
        {"hand": ["N", "N"]},
        {"hand": ["?"], "available": ["win"]},
        {"offered": "6pr"},
        {"context": {"rivers": [[], ["C", "P"], [], []]}, "in_river": True},
        {"in_river": True},
        {"save": True},
    ],
)
def test_invalid_call_rejected(client, bad):
    assert client.post("/api/live/call", json={**BASE, **bad}).status_code == 422


def test_chi_requires_previous_seat_and_correct_action_window(client):
    example = {"hand": CHI, "offered": "5mr", "seat": 3}
    for params in ({"seat": 2}, {"available": ["pon"]}):
        assert client.post("/api/live/call", json={**example, **params}).json()["advice"] is None
    result = client.post("/api/live/call", json=example).json()["advice"]
    assert result["action"] == "chi" and result["consumed"] == ["3m", "4m"]
    assert result["discard"] == "E"


@pytest.mark.browser
@pytest.mark.parametrize(
    ("notation", "seat", "face", "headline"),
    [
        ("123m123p67s44p77z9m", "1", "C", "建议碰 中，再打九万"),
        ("234m234p23s44p34m1z", "3", "5mr", "建议吃 赤五万，再打东"),
    ],
)
def test_manual_offer_in_narrow_window(browser, base_url, notation, seat, face, headline):
    page = browser.new_page(viewport={"width": 320, "height": 500})
    page.set_default_timeout(4500)
    try:
        page.goto(base_url + "live.html")
        page.locator("#edit").click()
        page.locator("#hand-input").fill(notation)
        page.locator("#apply-hand").click()
        page.locator('#live-panel[data-status="waiting"]').wait_for()
        assert page.locator("#judge-call").is_hidden()
        page.locator("#edit-table").click()
        page.locator("#judge-call").click()
        page.locator("#call-seat").select_option("2")
        assert not page.locator('#call-options [data-tile="5mr"]').count()
        page.locator("#call-seat").select_option(seat)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator(f'#call-options [data-tile="{face}"]').click()
        page.wait_for_function("document.querySelector('#message').textContent.includes('手动核对')")
        assert page.locator("#headline").inner_text() == headline
        assert page.locator("#answer").is_hidden()
        page.locator("#edit").click()
        page.locator("#hand-input").fill("123m405p678s11347z")
        page.locator("#apply-hand").click()
        page.locator("#answer").wait_for()
        assert page.locator("#judge-call").is_hidden()
        assert page.locator("#call-editor").is_hidden()
        assert "手动核对" not in page.locator("#message").text_content()
    finally:
        page.close()

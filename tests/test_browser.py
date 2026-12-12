"""Exercise the local website against a real isolated HTTP service.

No game client or account is involved. Tests use deterministic rule bots so
they can run with and without the optional ONNX files.
"""

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from quehun import server

pytestmark = pytest.mark.browser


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


@pytest.fixture
def visit(browser, base_url):
    pages, errors = [], []

    def open_table(width=1280, height=720, touch=False):
        page = browser.new_page(
            viewport={"width": width, "height": height},
            has_touch=touch,
            is_mobile=touch,
            reduced_motion="reduce",
        )
        pages.append(page)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(5000)
        page.add_init_script(
            """if (!sessionStorage.getItem('min.options.v1')) {
              sessionStorage.setItem('min.options.v1', JSON.stringify({engine:'rules'}))
            }"""
        )
        page.goto(base_url, wait_until="networkidle")
        wait_ready(page)
        return page

    yield open_table
    for page in pages:
        page.close()
    assert not errors


def wait_ready(page):
    page.locator('#felt[aria-busy="false"]').wait_for()
    page.locator(".hand").wait_for()


def state(page):
    game_id = page.evaluate("JSON.parse(sessionStorage.getItem('min.active-game.v1'))")
    return page.request.get(page.url + "api/games/" + game_id).json()


def assert_board_fits(page):
    """The actual center of every legal button must remain clickable."""
    failures = page.evaluate("""() => {
        const out = [];
        if (document.body.scrollWidth > innerWidth) out.push('horizontal overflow');
        const table = document.querySelector('.felt').getBoundingClientRect();
        const hits = Array.from(document.querySelectorAll('[data-play]'));
        for (const element of hits) {
            const box = element.getBoundingClientRect();
            const target = document.elementFromPoint(box.x + box.width/2, box.y + box.height/2);
            if (!element.contains(target)) out.push(element.outerHTML);
            if (box.left < table.left || box.right > table.right) out.push('outside felt');
        }
        return out;
    }""")
    assert not failures, failures[:2]


def test_desktop_action_settings_keyboard_and_resume(visit):
    page = visit()
    initial = state(page)
    assert initial["version"] == 0
    assert page.locator(".slot").count() == 14
    assert page.locator(".slot.drawn").count() == 1
    assert page.locator(".wall .backs .back").count() == 39
    assert page.locator(".symbols symbol").count() == 37
    assert page.locator("#source b").inner_text() == "规则策略"
    assert_board_fits(page)

    page.get_by_role("button", name="操作说明").click()
    assert page.get_by_role("dialog").is_visible()
    page.keyboard.press("Escape")
    page.get_by_role("button", name="新对局").click()
    page.get_by_role("button", name="取消").click()
    assert state(page) == initial

    toggle = page.get_by_role("switch", name="显示建议")
    toggle.click()
    assert toggle.get_attribute("aria-checked") == "false"
    assert not page.locator(".suggested, [data-candidate]").count()
    slots = page.locator(".slot[data-play]")
    slots.first.focus()
    page.keyboard.press("ArrowRight")
    assert slots.nth(1).evaluate("(button) => document.activeElement === button")
    with page.expect_response("**/play") as played:
        page.keyboard.press("Enter")
    wait_ready(page)
    assert played.value.ok
    after = played.value.json()
    assert after["version"] == 1
    assert len(after["players"][0]["river"]) == 1
    page.reload(wait_until="networkidle")
    wait_ready(page)
    assert state(page) == after
    assert not page.locator(".suggested").count()
    toggle.click()
    assert page.locator(".suggested").count() == 1

    page.get_by_role("button", name="新对局").click()
    for choice in ("雀豪", "三星", "西", "规则策略"):
        page.get_by_role("radio", name=choice, exact=True).check()
    page.get_by_role("button", name="确认开局").click()
    wait_ready(page)
    other = state(page)
    assert other["id"] != after["id"]
    assert (other["rank"], other["stars"], other["seat"]) == ("雀豪", 3, 2)
    assert other["players"][0]["start_seat"] == 2
    assert "雀豪三" in page.locator("#mode").inner_text()
    assert page.locator("tbody .me th").inner_text().startswith("3")


def test_touch_requires_confirmation_and_can_change_selection(visit):
    page = visit(360, 760, touch=True)
    assert_board_fits(page)
    slots = page.locator(".slot[data-play]")
    slots.first.tap()
    assert page.locator("#confirm-tile").is_visible()
    slots.nth(1).tap()
    assert slots.nth(1).get_attribute("data-play") == page.locator(".chosen").get_attribute("data-play")
    assert state(page)["version"] == 0
    with page.expect_response("**/play") as played:
        page.locator("#confirm-tile").tap()
    wait_ready(page)
    assert played.value.json()["version"] == 1
    assert not page.locator(".chosen").count()
    for width, height in ((320, 568), (390, 844), (768, 1024), (1024, 768), (1920, 1080)):
        page.set_viewport_size({"width": width, "height": height})
        assert_board_fits(page)


def test_stale_action_resyncs_without_playing_twice(visit):
    page = visit()
    before = state(page)
    response = page.request.post(
        page.url + "api/games/" + before["id"] + "/play",
        data={"version": 0, "index": before["advice"]["index"]},
    )
    assert response.ok
    with page.expect_response("**/play") as stale:
        page.locator(".suggested").click()
    wait_ready(page)
    assert stale.value.status == 409
    assert page.get_by_role("alert").is_visible()
    assert state(page) == response.json()
    with page.expect_response("**/play") as fresh:
        page.locator(".suggested").click()
    wait_ready(page)
    assert fresh.value.ok
    assert state(page)["version"] == 2


def test_resume_after_service_expired_previous_game(visit):
    page = visit()
    expired = state(page)
    page.evaluate("sessionStorage.setItem('min.active-game.v1', JSON.stringify('expired-game'))")
    page.reload(wait_until="networkidle")
    wait_ready(page)
    assert "已过期" in page.get_by_role("alert").inner_text()
    assert state(page)["id"] != expired["id"]
    assert page.locator(".suggested").is_enabled()


def test_dense_call_options_keep_red_fives_and_do_not_overlap_rivers(visit):
    # A synthetic layout stress fixture, not a policy or rule-engine test.
    page = visit()
    sample = state(page)
    for player in sample["players"]:
        player["river"] = [
            {"tile": f"{i % 9 + 1}m", "riichi": i == 8, "called": False} for i in range(17)
        ]
    sample["last_discard"] = {"seat": 3, "tile": "5p"}
    sample["actions"] = [
        {"index": i, "type": k, "tile": "5p", "label": label, "consumed": used}
        for i, (k, label, used) in enumerate(
            [
                ("chi", "吃 三筒＋四筒", ["3p", "4p"]),
                ("chi", "吃 三筒＋四筒", ["3p", "4p"]),
                ("chi", "吃 四筒＋六筒", ["4p", "6p"]),
                ("chi", "吃 六筒＋七筒", ["6p", "7p"]),
                ("pon", "碰 赤五筒＋五筒", ["5pr", "5p"]),
                ("pon", "碰 五筒＋五筒", ["5p", "5p"]),
                ("daiminkan", "明杠五筒", ["5pr", "5p", "5p"]),
                ("hora", "荣和", []),
                ("none", "过", []),
            ]
        )
    ]
    sample["advice"].update(index=1, candidates=[{"index": 1}])
    page.route("**/api/games/**", lambda route: route.fulfill(json=sample))
    page.reload(wait_until="networkidle")
    wait_ready(page)
    assert page.locator("button.chi").count() == 3
    assert page.locator("button.pon").count() == 2
    assert page.locator(".suggested").get_attribute("data-play") == "1"
    for width, height in ((320, 568), (390, 844), (688, 760), (800, 860), (1024, 600), (1280, 720)):
        page.set_viewport_size({"width": width, "height": height})
        assert_board_fits(page)
        assert page.evaluate("""() => {
            const rect = sel => document.querySelector(sel).getBoundingClientRect();
            return rect('.river.s0').bottom <= rect('.action-strip').top
                && rect('.river.s2').top >= rect('.wall.s2').bottom
                && rect('.action-strip').bottom <= rect('.hand').top;
        }"""), (width, height)


@pytest.mark.slow
def test_full_match_from_first_discard_to_new_table(visit):
    page = visit(1366, 768)
    current = state(page)
    actions = set()
    rounds = 0
    for _ in range(1000):
        if current["phase"] == "game_end":
            assert rounds > 0
            points = f"{current['pt']:+,}" if current["pt"] else "0"
            assert f"{points} PT" in page.locator(".summary").inner_text()
            assert {"reach", "none", "pon", "dahai", "hora"} <= actions
            page.get_by_role("button", name="再来一场").click()
            page.get_by_role("button", name="确认开局").click()
            wait_ready(page)
            assert state(page)["id"] != current["id"]
            return
        if current["phase"] == "round_end":
            rounds += 1
            assert page.locator(".summary li").count() == 4
            button = page.get_by_role("button", name="下一局")
            endpoint = "next"
        else:
            assert_board_fits(page)
            index = current["advice"]["index"]
            action = current["actions"][index]
            actions.add(action["type"])
            button = page.locator(".suggested")
            assert int(button.get_attribute("data-play")) == index
            endpoint = "play"
        with page.expect_response("**/" + endpoint) as response:
            button.click()
        wait_ready(page)
        assert response.value.ok
        next_state = response.value.json()
        assert next_state["version"] == current["version"] + 1
        current = next_state
    pytest.fail("The complete four-player match never ended")

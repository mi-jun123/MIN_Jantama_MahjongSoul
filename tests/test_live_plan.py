"""Live predictions, time-ordered river changes and manual override in a disposable tab."""

import pytest
from fastapi.testclient import TestClient
from test_live_actions import CHI, PON, change_buttons, headline, no_call_titles, start_scene
from test_live_browser import sidebar as sidebar
from test_live_browser import status

from quehun import server

DRAGONS = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p C C 9m".split()


def test_forecast_api_is_stateless_and_never_promotes_a_future_action():
    path = "/api/live/plan"
    with TestClient(server.create_app(), base_url="http://127.0.0.1") as client:
        entry = {"hand": DRAGONS}
        response = client.post(path, json=entry)
        assert response.headers["cache-control"] == "no-store"
        forecast = response.json()
        assert forecast["status"] == "ready" and "advice" not in forecast
        pon = next(option for option in forecast["options"] if option["offered"] == "C")
        assert pon["action"] == "pon" and pon["discard"] == "9m"
        assert pon["combinations"] == [["C", "C"]]
        context = {"rivers": [[], ["C"], ["C"], []]}
        exhausted = client.post(path, json={**entry, "context": context}).json()
        assert all(item["offered"] != "C" for item in exhausted["options"])
        locked = {"riichi": [True, False, False, False]}
        assert client.post(path, json={**entry, "context": locked}).json()["status"] == "locked"
        assert client.post(path, json=entry).json()["options"] == forecast["options"]
        for bad in ({"offered": "C"}, {"hand": ["1s"] * 4 + ["?"]}, {"hand": ["E", "E"]}):
            assert client.post(path, json={**entry, **bad}).status_code == 422
        assert (
            client.post(path, json=entry, headers={"Origin": "https://invalid.test"}).status_code == 403
        )


def audit_plan(page, delay=False):
    page.evaluate(
        """delay => {
        const post = window.fetch;
        capture.planned = [];
        window.fetch = async (url, options) => {
            if (url !== '/api/live/plan') return post(url, options);
            capture.planned.push(JSON.parse(options.body));
            const response = await post(url, options);
            if (!delay) return response;
            const data = await response.json();
            await new Promise(resolve => { capture.finishPlan = resolve });
            return Response.json(data);
        };
    }""",
        delay,
    )


@pytest.mark.browser
def test_forecast_works_without_table_permission_and_does_not_repeat_on_hover(sidebar, base_url):
    page = sidebar
    audit_plan(page)
    page.evaluate("capture.hold = 2")
    start_scene(page, base_url, DRAGONS, [], auto=False)
    page.wait_for_function("!!capture.release")
    assert page.evaluate("capture.planned") == []
    page.evaluate("capture.release()")
    headline(page, "吃碰预判")
    assert "碰 中 → 打九万" in page.locator("#message").inner_text()
    assert page.locator("#judge-call").is_hidden()
    change_buttons(page, [])
    assert page.evaluate("capture.planned") == [{"hand": DRAGONS}]
    assert not page.evaluate("capture.submitted.length || capture.reads")
    no_call_titles(page)
    page.locator("#stop").click()
    status(page, "idle")
    assert "碰 中" not in page.locator("#message").inner_text()


@pytest.mark.browser
@pytest.mark.parametrize("stop", ["new_hand", "win", "real_call"])
def test_late_forecast_never_replaces_newer_evidence(sidebar, base_url, stop):
    page = sidebar
    audit_plan(page, delay=True)
    start_scene(page, base_url, CHI, [])
    page.wait_for_function("!!capture.finishPlan")
    if stop == "new_hand":
        page.evaluate("capture.count = 14")
        status(page, "ready")
    elif stop == "win":
        change_buttons(page, ["chi", "win"])
        headline(page, "核对和牌")
    else:
        change_buttons(page, ["chi"])
        headline(page, "建议吃")
    before = page.locator("#recommendation").inner_text()
    page.evaluate("""async () => {
        capture.finishPlan();
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
    }""")
    assert page.locator("#recommendation").inner_text() == before


def add_markers(page):
    page.evaluate("""() => {
        const post = window.fetch;
        window.fetch = async (url, options) => {
            const response = await post(url, options);
            if (url !== '/api/live/table') return response;
            const data = await response.json();
            const river_slots = data.context.rivers.map(row => row.map((_, i) => i));
            if (capture.skipped) river_slots[3][1] = 3;
            return Response.json({...data, river_slots, glow:capture.glow});
        };
    }""")


@pytest.mark.browser
@pytest.mark.parametrize(("hand", "prompt", "action"), [(CHI, "chi", "吃"), (PON, "pon", "碰")])
def test_one_new_river_slot_can_replace_missing_highlight(sidebar, base_url, hand, prompt, action):
    page = sidebar
    add_markers(page)
    start_scene(page, base_url, hand, [], highlighted=False)
    page.locator("#table-facts").wait_for()
    page.evaluate("capture.context.rivers[3].push('2p')")
    change_buttons(page, [prompt])
    headline(page, "建议" + action)
    assert page.evaluate("capture.submitted.at(-1).offered") == "2p"
    assert "river_slots" not in page.evaluate("capture.submitted.at(-1).context")
    change_buttons(page, [])
    page.wait_for_function("!document.querySelector('#headline').textContent.includes('建议')")
    assert page.locator("#answer").is_hidden()


@pytest.mark.browser
def test_recovered_gap_does_not_create_a_new_offer(sidebar, base_url):
    page = sidebar
    add_markers(page)
    page.evaluate("capture.skipped = true")
    start_scene(page, base_url, CHI, [], highlighted=False)
    page.locator("#table-facts").wait_for()
    page.evaluate("capture.skipped = false; capture.context.rivers[3].push('2p')")
    change_buttons(page, ["chi"])
    page.wait_for_function("capture.calls > capture.before + 2")
    no_call_titles(page)
    assert not page.evaluate("capture.submitted")


@pytest.mark.browser
def test_conflicting_arrow_and_append_never_publish_an_old_offer(sidebar, base_url):
    page = sidebar
    add_markers(page)
    start_scene(page, base_url, PON, [], highlighted=False)
    page.locator("#table-facts").wait_for()
    page.evaluate("""() => {
        capture.offer = {seat:3, tile:'2p'};
        capture.context.rivers[1].push('4s');
    }""")
    change_buttons(page, ["pon"])
    page.wait_for_function("capture.calls > capture.before + 2")
    no_call_titles(page)
    assert not page.evaluate("capture.submitted")


@pytest.mark.browser
@pytest.mark.parametrize("stop", [False, True])
def test_transient_plan_failure_retries_only_while_the_hand_is_current(sidebar, base_url, stop):
    page = sidebar
    page.evaluate("""() => {
        const post = window.fetch;
        capture.plans = 0;
        window.fetch = async (url, options) => {
            if (url === '/api/live/plan' && ++capture.plans === 1) {
                throw new TypeError('Local service restarting');
            }
            return post(url, options);
        };
    }""")
    start_scene(page, base_url, DRAGONS, [], auto=False)
    page.wait_for_function("capture.plans === 1")
    if stop:
        page.locator("#stop").click()
        page.wait_for_timeout(470)
        assert page.evaluate("capture.plans") == 1
        assert page.locator("#plan-faces").is_hidden()
    else:
        headline(page, "吃碰预判")
        assert page.evaluate("capture.plans") == 2
        assert page.locator("#plan-faces .pai").count() == 4
        assert not page.evaluate("capture.reads")


@pytest.mark.browser
def test_automatic_winds_and_correction_use_the_right_pair(sidebar, base_url):
    page = sidebar
    winds = [t if t != "C" else "E" for t in DRAGONS]
    start_scene(page, base_url, winds, [], highlighted=False)
    page.locator("#table-facts").wait_for()
    page.evaluate("Object.assign(capture.context, {round_wind:'S', seat_wind:'E'})")
    page.wait_for_function("document.querySelector('#message').textContent.includes('碰 东')")
    hint = page.locator("#table-hint").inner_text()
    assert "南场" in hint and "自风东" in hint
    page.locator("#edit-table").click()
    assert page.locator("#seat-wind").input_value() == "E"
    page.locator("#seat-wind").select_option("N")
    page.locator("#judge-call").click()
    page.locator('#call-options [data-tile="E"]').click()
    headline(page, "建议过")
    assert "役" in page.locator("#message").inner_text()
    assert page.evaluate("capture.submitted.at(-1).context.seat_wind") == "N"
    assert page.evaluate("capture.submitted.at(-1).context.round_wind") == "S"


@pytest.mark.browser
def test_glow_and_confirmed_prompts_can_identify_a_discard_without_an_arrow(sidebar, base_url):
    page = sidebar
    add_markers(page)
    page.evaluate("capture.glow = {seat:3,tile:'2p'}")
    start_scene(page, base_url, CHI, ["chi"], highlighted=False)
    headline(page, "建议吃 二筒，再打东")
    assert len(page.evaluate("capture.submitted")) == 1
    page.evaluate("capture.glow = null")
    page.wait_for_function("!document.querySelector('#headline').textContent.includes('建议')")


@pytest.mark.browser
def test_manual_correction_keeps_its_palette_and_focus_on_river_refresh(sidebar, base_url):
    page = sidebar
    start_scene(page, base_url, DRAGONS, [], highlighted=False)
    headline(page, "吃碰预判")
    page.locator("#edit-table").click()
    page.locator("#judge-call").click()
    page.locator("#call-seat").select_option("1")
    option = page.locator('#call-options [data-tile="C"]')
    option.focus()
    page.evaluate("""() => {
        capture.option = document.activeElement;
        capture.context.rivers[1].push('9s');
    }""")
    page.wait_for_function("document.querySelector('#river-count').textContent.includes('3 张')")
    assert page.evaluate("capture.option.isConnected && capture.option === document.activeElement")
    assert page.locator("#call-seat").input_value() == "1"
    option.click()
    headline(page, "建议碰 中")
    assert page.locator("#table-editor").is_hidden()

"""Prompt and latest-discard races in a synthetic, isolated shared tab."""

import pytest
from test_live_browser import sidebar as sidebar
from test_live_browser import status

pytestmark = pytest.mark.browser

CHI = "2m 3m 4m 5p 6p 7p 2s 3s 7s 7s 3p 4p E".split()
PON = "2m 3m 4m 6p 7p 8p 6s 7s 4s 4s 2p 2p 9m".split()
PASS = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p 3m 4m 9m".split()
TENPAI = "1m 2m 3m 4p 5pr 6p 7m 8m 9m 3s 4s E E N".split()

# The existing fixture supplies real canvas video frames and real JPEG crops.
# Extend only its recognition responses. The call decision is made by the
# application's /api/live/call endpoint, including validation of the river.
SCENE = """
([waiting, prompts, highlighted, delay]) => {
    capture.count = 13;
    capture.waiting = {...waiting, prompts};
    capture.context = {
        indicators: [], rivers: [[],[],[],['N','2p']], riichi: Array(4).fill(false), melds: [],
    };
    capture.offer = highlighted ? {seat:3, tile:'2p'} : null;
    capture.submitted = [];
    capture.titles = [];
    capture.delayCall = delay;
    const heading = document.getElementById('headline');
    new MutationObserver(() => capture.titles.push(heading.textContent))
        .observe(heading, {childList:true, subtree:true, characterData:true});
    const post = window.fetch;
    window.fetch = async (url, options) => {
        if (url === '/api/live/table') {
            const offer = capture.offer;
            const response = await post(url, options);
            return Response.json({...await response.json(), offer});
        }
        if (url !== '/api/live/call') return post(url, options);
        capture.submitted.push(JSON.parse(options.body));
        const response = await post(url, options);
        if (!capture.delayCall) return response;
        // Already received before cancellation. Deliver it to the UI only
        // after the button has disappeared or the hand has changed.
        const data = await response.json();
        await new Promise(resolve => { capture.releaseCall = resolve; });
        return Response.json(data, {status: response.status});
    };
}
"""


def hand_result(page, base_url, hand):
    reply = page.request.post(base_url + "api/live/hand", data={"hand": hand})
    assert reply.ok
    return reply.json()


def start_scene(page, base_url, hand, prompts, *, highlighted=True, delay=False, auto=True, model=False):
    # The rule baseline prefers chi/pon here. A model may independently pass.
    page.locator("#model-auto").set_checked(model)
    page.evaluate(SCENE, [hand_result(page, base_url, hand), prompts, highlighted, delay])
    if auto:
        page.locator("#table-auto").check()
    page.locator("#share").click()
    page.wait_for_function("capture.calls >= 2")


def change_buttons(page, prompts, *, hold_second=False):
    page.evaluate(
        """([prompts, hold]) => {
        capture.before = capture.calls;
        capture.waiting = {...capture.waiting, prompts};
        capture.hold = hold ? capture.before + 2 : 0;
        capture.lift = capture.lift ? 0 : 12;
    }""",
        [prompts, hold_second],
    )
    page.wait_for_function("capture.calls > capture.before")


def headline(page, text):
    page.wait_for_function(
        "label => document.getElementById('headline').textContent.includes(label)", arg=text
    )
    assert page.locator("#headline").is_visible()


def no_call_titles(page):
    assert not any(
        word in title
        for title in page.evaluate("capture.titles")
        for word in ("建议吃", "建议碰", "建议过")
    )


@pytest.mark.parametrize(
    ("hand", "button", "title", "reason"),
    [(CHI, "chi", "建议吃", "断幺"), (PON, "pon", "建议碰", "断幺"), (PASS, "chi", "建议过", "役")],
)
def test_two_matching_prompt_frames_and_highlight_are_required(
    sidebar, base_url, hand, button, title, reason
):
    page = sidebar
    start_scene(page, base_url, hand, [])
    page.locator("#table-facts").wait_for()
    # The concealed hand is already confirmed. A new button still needs its
    # own second read, even with the same recognized hand and latest discard.
    change_buttons(page, [button], hold_second=True)
    page.wait_for_function("!!capture.release")
    no_call_titles(page)
    assert not page.evaluate("capture.submitted")
    page.evaluate("capture.release()")
    headline(page, title)
    assert reason in page.locator("#message").inner_text()
    body = page.evaluate("capture.submitted.at(-1)")
    assert body["hand"] == hand
    assert body["available"] == [button]
    assert body["in_river"] is True
    assert (body["seat"], body["offered"]) == (3, "2p")
    assert body["context"]["rivers"][3][-1] == body["offered"]
    assert page.locator("#answer").is_hidden()
    if button == "pon":
        page.locator("#table-auto").uncheck()
    else:
        change_buttons(page, [])
    page.wait_for_function("!document.getElementById('headline').textContent.includes('建议')")
    assert reason not in page.locator("#message").inner_text()


@pytest.mark.parametrize("prompts", [["win"], ["pon", "win"]])
def test_win_prompt_has_priority_even_if_pon_would_be_recommended(sidebar, base_url, prompts):
    page = sidebar
    start_scene(page, base_url, PON, prompts)
    headline(page, "核对和牌")
    assert page.locator("#answer").is_hidden()
    assert "建议过" not in page.locator("#message").inner_text()
    no_call_titles(page)


@pytest.mark.parametrize("auto", [True, False])
def test_ambiguous_last_tile_or_disabled_table_never_guesses_a_call(sidebar, base_url, auto):
    page = sidebar
    start_scene(page, base_url, CHI, ["chi"], highlighted=not auto, auto=auto)
    # Force another real hand recheck. The last tile of a readable river
    # alone is insufficient evidence of which player just discarded.
    change_buttons(page, ["chi"])
    if auto:
        page.locator("#table-facts").wait_for()
    else:
        assert not page.evaluate("capture.reads")
    assert not page.evaluate("capture.submitted")
    no_call_titles(page)


@pytest.mark.parametrize("offer", [None, {"seat": 3, "tile": "3p"}])
def test_unchanged_prompt_loses_advice_if_highlight_vanishes_or_disagrees(sidebar, base_url, offer):
    page = sidebar
    start_scene(page, base_url, CHI, ["chi"])
    headline(page, "建议吃")
    page.evaluate("value => {capture.offer = value; capture.readsBefore = capture.masks.length}", offer)
    page.wait_for_function("""() => capture.masks.length > capture.readsBefore &&
        !document.getElementById('headline').textContent.includes('建议')""")
    assert "断幺" not in page.locator("#message").inner_text()
    assert page.evaluate("capture.submitted.every(entry => entry.offered === '2p')")


def test_new_highlighted_seat_is_not_confused_with_the_identical_last_discard(sidebar, base_url):
    page = sidebar
    start_scene(page, base_url, PON, ["pon"])
    headline(page, "建议碰")
    assert "上家" in page.locator("#message").inner_text()
    page.evaluate("""() => {
        capture.offer = {seat:1, tile:'2p'};
        capture.context.rivers[1] = ['2p'];
    }""")
    page.wait_for_function("document.getElementById('message').textContent.includes('下家')")
    headline(page, "建议碰")
    assert page.evaluate("capture.submitted.at(-1).seat") == 1


@pytest.mark.parametrize("interruption", ["toggle", "button", "hand", "win"])
def test_delayed_call_response_cannot_restore_withdrawn_action(sidebar, base_url, interruption):
    page = sidebar
    start_scene(page, base_url, PON, ["pon"], delay=True)
    page.wait_for_function("!!capture.releaseCall")
    if interruption == "toggle":
        page.locator("#table-auto").uncheck()
    elif interruption == "button":
        change_buttons(page, [])
    elif interruption == "win":
        change_buttons(page, ["pon", "win"])
        headline(page, "核对和牌")
    else:
        page.evaluate("capture.count = 14")
        status(page, "ready")
    page.evaluate("""async () => {
        capture.releaseCall();
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
    }""")
    no_call_titles(page)
    if interruption == "hand":
        assert page.locator("#answer").is_visible()
    if interruption == "win":
        assert "核对和牌" in page.locator("#headline").inner_text()


def test_conditional_riichi_hint_is_only_for_current_closed_tenpai(sidebar, base_url):
    page = sidebar
    data = hand_result(page, base_url, TENPAI)
    assert data["riichi_advice"]["action"] == "riichi"
    page.evaluate("value => capture.ready = value", data)
    page.locator("#share").click()
    status(page, "ready")
    hint = page.locator("#riichi-hint")
    assert hint.is_visible() and "建议立直" in hint.inner_text()
    assert "按钮" in hint.inner_text()
    page.evaluate("capture.ready = {...capture.ready, prompts:['win']}; capture.lift = 12")
    headline(page, "核对和牌")
    assert hint.is_hidden() and page.locator("#answer").is_hidden()
    page.evaluate("capture.count = 13")
    status(page, "waiting")
    assert hint.is_hidden()
    page.evaluate("capture.ready = capture.other; capture.count = 14")
    status(page, "ready")
    assert hint.is_hidden()

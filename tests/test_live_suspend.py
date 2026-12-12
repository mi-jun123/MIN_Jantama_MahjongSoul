"""A short live edit or a PiP transition must not change action legality."""

import pytest
from test_live_actions import change_buttons, headline, start_scene
from test_live_browser import change_to_waiting, start_call_scene, status
from test_live_browser import sidebar as sidebar

pytestmark = pytest.mark.browser

DRAGONS = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p C C 9m".split()
FIVES = "2m 3m 4m 2p 3p 4p 6s 7s 4s 4s 5mr 5m 9m".split()


def cancel_edit(page):
    page.locator("#edit").click()
    before = page.evaluate("capture.calls")
    page.locator("#cancel-edit").click()
    page.wait_for_function("n => capture.calls >= n + 2", arg=before)


def test_cancel_edit_keeps_own_riichi_lock_if_marker_disappears(sidebar):
    page = sidebar
    page.evaluate("""capture.context = {
        indicators: ['4s'], rivers: [['9m'], [], [], []], riichi: [true, false, false, false]
    }""")
    page.locator("#table-auto").check()
    page.locator("#share").click()
    headline(page, "本人已立直")
    page.locator('#table-section[data-used="true"]').wait_for()
    page.evaluate("capture.context = null")
    cancel_edit(page)
    headline(page, "请核对立直")
    assert page.locator("#answer").is_hidden()
    assert page.locator("#table-auto").is_checked()
    page.locator("#stop").click()
    page.locator("#share").click()
    status(page, "ready")
    assert page.locator("#answer").is_visible()


def test_cancel_edit_preserves_kuikae_only_until_next_turn(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url)
    page.evaluate("capture.delayDecision = false; capture.count = 11")
    status(page, "ready")
    assert page.locator("#best").inner_text() == "建议打 九万"
    cancel_edit(page)
    status(page, "ready")
    assert "三筒、六筒" in page.locator("#message").inner_text()
    assert page.locator("#best").inner_text() == "建议打 九万"
    assert set(page.evaluate("capture.shown.filter(Boolean)")) == {"建议打 九万"}
    change_to_waiting(page, 10)
    page.evaluate("capture.count = 11")
    status(page, "ready")
    assert page.locator("#best").inner_text() == "建议打 三筒"


@pytest.mark.parametrize("pending", [False, True])
def test_docking_discards_manual_call_and_its_late_reply(sidebar, base_url, pending):
    page = sidebar
    if not page.evaluate("!!window.documentPictureInPicture"):
        pytest.skip("Document PiP unavailable")
    start_scene(page, base_url, DRAGONS, [], auto=False, delay=pending)
    headline(page, "吃碰预判")
    with page.context.expect_page() as floating:
        page.locator("#pin").click()
    pip = floating.value
    pip.locator("#edit-table").click()
    pip.locator("#judge-call").click()
    pip.locator('#call-options [data-tile="C"]').click()
    if pending:
        page.wait_for_function("!!capture.releaseCall")
    else:
        headline(pip, "建议碰")
        assert "手动核对" in pip.locator("#message").inner_text()
    pip.locator("#pin").click()
    status(page, "waiting")
    if pending:
        page.evaluate("capture.releaseCall()")
    headline(page, "吃碰预判")
    assert "手动核对" not in page.locator("#message").inner_text()
    if pending:
        assert not any("建议碰" in text for text in page.evaluate("capture.titles"))


@pytest.mark.parametrize(
    ("button", "excluded", "outcome"), [("chi", "4s", "建议过"), ("pon", "1m", "建议碰")]
)
def test_manual_offered_tile_respects_confirmed_button_subset(
    sidebar, base_url, button, excluded, outcome
):
    page = sidebar
    start_scene(page, base_url, FIVES, [button], auto=False)
    headline(page, "来牌待确认")
    page.locator("#edit-table").click()
    page.locator("#judge-call").click()
    assert page.locator(f'#call-options [data-tile="{excluded}"]').count() == 0
    # 5m fits both a sequence and a triplet. Only pon leads to a good play.
    page.locator('#call-options [data-tile="5m"]').click()
    headline(page, outcome)
    assert page.evaluate("capture.submitted.at(-1).available") == [button]
    assert "手动核对" in page.locator("#message").inner_text()


def test_open_call_palette_tracks_confirmed_buttons_on_same_hand(sidebar, base_url):
    page = sidebar
    start_scene(page, base_url, FIVES, ["chi"], auto=False)
    headline(page, "来牌待确认")
    page.locator("#edit-table").click()
    page.locator("#judge-call").click()
    sequence = page.locator('#call-options [data-tile="1m"]')
    triplet = page.locator('#call-options [data-tile="4s"]')
    shared = page.locator('#call-options [data-tile="5m"]').element_handle()
    assert sequence.is_visible() and not triplet.count()
    change_buttons(page, ["pon"])
    # An intermediate, unconfirmed button frame may permit both options.
    page.wait_for_function("""() =>
        !document.querySelector('#call-options [data-tile="1m"]') &&
        !!document.querySelector('#call-options [data-tile="4s"]')""")
    assert page.locator("#call-editor").is_visible()
    assert shared.evaluate("node => node.isConnected")
    triplet.click()
    page.wait_for_function("capture.submitted.length === 1")
    assert page.evaluate("capture.submitted[0].available") == ["pon"]

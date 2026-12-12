"""Regression for table display flicker in a synthetic shared tab."""

import pytest
from test_live_browser import sidebar as sidebar
from test_live_browser import status

pytestmark = pytest.mark.browser


def _animate(page, display):
    # Observe actual removals, even if nodes are put back in the same frame.
    display.evaluate("""() => {
        window.changes = [];
        const observer = window.watch = new MutationObserver(records => {
            for (const r of records) {
                if (r.type === 'attributes' && r.oldValue === r.target.getAttribute('hidden')) continue;
                if (r.type === 'characterData' && r.oldValue === r.target.data) continue;
                changes.push([r.type, r.target.id || r.target.parentElement?.id]);
            }
        });
        for (const id of ['hand','answer','table-state','table-hint','table-facts','indicators']) {
            observer.observe(document.getElementById(id), {
                childList:true, subtree:true, characterData:true, characterDataOldValue:true,
                attributes:true, attributeFilter:['hidden'], attributeOldValue:true
            });
        }
    }""")
    # Wait for actual generated frames and a table re-read, independent of wall-clock speed.
    page.evaluate("""() => {
        capture.refreshes = capture.masks.length;
        capture.ticks = 0;
        capture.animate = true;
    }""")
    page.wait_for_function("capture.ticks >= 12 && capture.masks.length > capture.refreshes")
    page.evaluate("capture.animate = false")
    assert display.evaluate("() => {watch.disconnect(); return changes}") == []


def test_animation_does_not_clear_hand_or_table_and_real_actions_still_update(sidebar):
    page = sidebar
    page.evaluate("""() => {
        capture.count = 13;
        capture.context = {
            indicators:['9m'], rivers:[['1m'], ['N','E'], ['2p'], ['1s']], riichi:Array(4).fill(false)
        };
        const post = window.fetch;
        window.fetch = async (url, options) => {
            const response = await post(url, options);
            if (url !== '/api/live/table') return response;
            return Response.json({...await response.json(), note:'只计入认出的河牌，立直请核对。'});
        };
        // Extend the fixture's synthetic frame with a flashing network badge
        // to the right of the tiles and a coloured strip above one face.
        const fill = CanvasRenderingContext2D.prototype.fillRect;
        CanvasRenderingContext2D.prototype.fillRect = function(x, y, w, h) {
            fill.call(this, x, y, w, h);
            if (!capture.animate || w !== 960 || h !== 540) return;
            const light = ++capture.ticks % 4 < 2;
            this.fillStyle = light ? '#ffe781' : '#164334';
            fill.call(this, 870, 484, 45, 28);
            this.fillStyle = light ? '#faaf35' : '#553617';
            fill.call(this, 345, 467, 46, 9);
        };
    }""")
    page.locator("#table-auto").check()
    page.locator("#share").click()
    status(page, "waiting")
    page.locator("#table-hint").wait_for()
    page.wait_for_function("capture.calls >= 2")
    display = page
    if page.evaluate("!!window.documentPictureInPicture"):
        with page.context.expect_page() as floating:
            page.locator("#pin").click()
        display = floating.value
    display.set_viewport_size({"width": 410, "height": 550})
    display.locator("#indicators svg").first.wait_for()
    _animate(page, display)
    assert display.locator("#hand button").count() == 13
    assert display.locator("#river-count").inner_text() == "已读河牌 5 张"

    page.evaluate("capture.count = 14")
    display.locator('#table-section[data-used="true"]').wait_for()
    status(display, "ready")
    _animate(page, display)
    assert display.locator("#answer").is_visible()
    page.evaluate("capture.replace = true")
    display.locator('#hand button:nth-child(5)[aria-label*="九筒"]').wait_for()
    status(display, "ready")
    page.evaluate("capture.count = 13; capture.replace = false")
    status(display, "waiting")
    assert display.locator("#answer").is_hidden()
    assert display.locator("#hand button").count() == 13
    display.locator("#stop").click()

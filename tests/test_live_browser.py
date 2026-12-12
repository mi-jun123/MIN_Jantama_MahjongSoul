"""Live sidebar in a disposable browser. Never capture a user tab or read any image files."""

import base64

import pytest

pytestmark = pytest.mark.browser

HAND = "1m 2m 3m 4p 5pr 5p 6s 7s 8s E E W N C".split()
COMPACT = "123m405p678s11347z"
BEFORE_CHI = "1m 3m 6m 8m 9m 3p 4p 5p 6p 6s 8s F F".split()
AFTER_CHI = "1m 3m 6m 8m 9m 3p 6p 6s 8s F F".split()

# Only the camera and recognition boundary are simulated. Frames go through the
# real browser crop, JPEG encoding, stability gate, controls and rendering.
CAPTURE = """
const frame = document.createElement('canvas');
frame.width = 960;
frame.height = 540;
const c = frame.getContext('2d');
const mock = window.capture = {
    lift: 0, count: 14, calls: 0, frozen: false, fail: false, hold: 0, states: [],
    decisions: [], shown: [],
};
function draw() {
    if (mock.frozen) return;
    c.fillStyle = '#123b32';
    c.fillRect(0, 0, 960, 540);
    for (let i = 0; i < mock.count; i++) {
        const x = 80 + 53 * i, y = 476 - (i === 4 ? mock.lift : 0);
        c.fillStyle = '#fffde7';
        c.fillRect(x, y, 46, 57);
        c.fillStyle = i === 4 ? '#990c12' : '#142632';
        if (mock.replace && i === 4) c.fillRect(x + 10, y + 14, 25, 28);
        else {
            c.fillRect(x + 9, y + 15, 27, 5);
            c.fillRect(x + 19, y + 14, 6, 29);
        }
    }
}
draw();
mock.png = () => frame.toDataURL().split(',')[1];
navigator.mediaDevices.getDisplayMedia = async options => {
    if (options.audio || options.video.displaySurface !== 'browser') throw Error('Capture scope');
    draw();
    const stream = frame.captureStream(12);
    mock.track = stream.getVideoTracks()[0];
    setInterval(draw, 83);
    return stream;
};
const real = window.fetch.bind(window);
window.fetch = async (url, options) => {
    if (url === '/api/live/hand' && JSON.parse(options.body).previous) {
        mock.decisions.push(JSON.parse(options.body));
        const response = await real(url, options);
        if (mock.delayDecision) await new Promise(resolve => {mock.releaseDecision = resolve});
        return response;
    }
    if (url !== '/api/live/frame') return real(url, options);
    if (options.body.type !== 'image/jpeg') throw Error('Expected an encoded crop');
    const result = mock.timeline?.[mock.count] ??
        (mock.count === 13 ? mock.waiting : mock.replace ? mock.other : mock.ready);
    if (++mock.calls === mock.hold) await new Promise(resolve => {mock.release = resolve});
    if (mock.fail) throw new TypeError('Local service offline');
    return Response.json(result);
};
"""


@pytest.fixture
def sidebar(browser, base_url):
    context = browser.new_context(viewport={"width": 380, "height": 740})
    errors, unexpected = [], []
    context.on("weberror", lambda event: errors.append(str(event.error)))
    context.set_default_timeout(6000)

    def local_only(route):
        if not route.request.url.startswith(base_url):
            unexpected.append(route.request.url)
            route.abort()
        else:
            route.continue_()

    context.route("**/*", local_only)
    page = context.new_page()
    page.add_init_script(CAPTURE)
    page.goto(base_url + "live.html")
    other = [*HAND[:4], "9p", *HAND[5:]]
    for name, hand in (("ready", HAND), ("waiting", HAND[:-1]), ("other", other)):
        reply = page.request.post(base_url + "api/live/hand", data={"hand": hand})
        assert reply.ok
        page.evaluate("([name, data]) => capture[name] = data", [name, reply.json()])
    yield page
    context.close()
    assert not errors
    assert not unexpected


def status(page, expected):
    page.locator(f'#live-panel[data-status="{expected}"]').wait_for()


def test_manual_notation_correction_and_layout(sidebar):
    page = sidebar
    status(page, "idle")
    assert "支持默认牌面和猫咪牌面" in page.locator("#message").inner_text()
    assert page.locator("#answer").is_hidden()
    assert page.locator("#hand button").count() == 0
    page.locator("#edit").click()
    assert page.locator("#palette button").count() == 37
    for code in ("8z", "5555m", "00p", "123m"):
        page.locator("#hand-input").fill(code)
        page.locator("#apply-hand").click()
        assert page.locator("#edit-error").is_visible()

    page.locator("#hand-input").fill(COMPACT.upper())
    with page.expect_request("**/api/live/hand") as req:
        page.locator("#apply-hand").click()
    assert req.value.post_data_json["hand"] == HAND
    status(page, "ready")
    assert page.locator("#hand button").count() == 14
    assert page.locator("#hand .suggested").count() == 1
    assert page.locator("#best").inner_text().startswith("建议打")
    page.locator("#improvements summary").click()
    page.locator("#alternatives summary").first.click()
    assert page.locator("details[open] .tiles .pai").count() > 1
    for width in (320, 376, 420, 1280):
        page.set_viewport_size({"width": width, "height": 720})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    page.locator("#hand button").nth(4).click()
    page.locator('#palette [data-tile="8p"]').click()
    assert page.locator("#hand-input").input_value() == "123m485p678s11347z"
    page.locator("#remove-tile").click()
    page.locator("#apply-hand").click()
    status(page, "waiting")
    assert page.locator("#answer").is_hidden()
    page.locator("#edit").click()
    page.locator("#clear-hand").click()
    assert not page.locator("#hand-input").input_value()
    page.locator("#hand-input").fill("123456m123p234s77z")
    page.locator("#apply-hand").click()
    status(page, "complete")
    assert page.locator("#answer").is_hidden()


def test_manual_retry_after_local_outage_and_pin_fallback(sidebar):
    page = sidebar
    page.evaluate("Object.defineProperty(window, 'documentPictureInPicture', {value: undefined})")
    page.locator("#pin").click()
    page.locator("#pin-hint").wait_for()
    page.route("**/api/live/hand", lambda route: route.abort(), times=1)
    page.locator("#edit").click()
    page.locator("#hand-input").fill(COMPACT)
    page.locator("#apply-hand").click()
    status(page, "error")
    page.locator("#edit").click()
    assert page.locator("#hand-input").input_value() == COMPACT
    page.locator("#apply-hand").click()
    status(page, "ready")


def test_confirm_two_frames_hover_then_withdraw_and_resume(sidebar):
    page = sidebar
    page.evaluate("capture.hold = 2")
    page.locator("#share").click()
    page.wait_for_function("!!capture.release")
    status(page, "checking")
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.release()")
    status(page, "ready")
    assert "新增" not in page.locator("#stats").inner_text()
    page.evaluate("""() => {
        const panel = document.querySelector('#live-panel');
        new MutationObserver(() => capture.states.push(panel.dataset.status))
          .observe(panel, {attributes:true, attributeFilter:['data-status']});
        capture.lift = 12;
    }""")
    page.wait_for_function("capture.calls >= 3")
    page.evaluate("capture.lift = 15")
    page.wait_for_function("capture.calls >= 4")
    assert page.evaluate("!capture.states.includes('checking')")
    status(page, "ready")

    # A different face in the same slot must trigger a new two-frame check.
    page.evaluate("""() => {
        capture.hold = capture.calls + 2;
        capture.release = null;
        capture.replace = true;
    }""")
    page.wait_for_function("!!capture.release")
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.release()")
    status(page, "ready")
    assert "九筒" in page.locator("#hand button").nth(4).get_attribute("aria-label")

    # Removing a tile must immediately withdraw the old recommendation, even
    # when the new observation has not yet received an API response.
    page.evaluate("""() => {
        capture.hold = capture.calls + 1;
        capture.release = null;
        capture.replace = false;
        capture.count = 13;
    }""")
    page.wait_for_function("!!capture.release")
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.release()")
    status(page, "waiting")
    page.locator("#edit").click()
    page.locator('#palette [data-tile="C"]').click()
    page.locator("#apply-hand").click()
    status(page, "ready")
    assert page.locator("#resume").is_visible()
    before = page.evaluate("capture.calls")
    page.wait_for_timeout(330)
    assert page.evaluate("capture.calls") == before
    page.locator("#resume").click()
    status(page, "waiting")
    page.locator("#stop").click()
    status(page, "idle")
    assert page.evaluate("capture.track.readyState") == "ended"
    assert page.locator("#hand button").count() == 0
    assert page.locator("#preview").is_hidden()


def test_extra_tile_uses_the_difference_even_after_sorting_and_forgets_after_pause(sidebar):
    page = sidebar
    # The 14th tile is red dragon. The actual extra tile is a red five,
    # sorted between existing tiles. Keep the normal five separate.
    page.evaluate("""() => {
        capture.waiting.hand = capture.ready.hand.filter(tile => tile !== '5pr');
        capture.count = 13;
    }""")
    page.locator("#share").click()
    status(page, "waiting")
    page.wait_for_function("capture.calls >= 2")
    page.evaluate("capture.count = 14")
    status(page, "ready")
    assert "新增赤五筒" in page.locator("#stats").inner_text()
    page.evaluate("capture.lift = 14")
    page.wait_for_function("capture.calls >= 5")
    assert "新增赤五筒" in page.locator("#stats").inner_text()
    page.locator("#edit").click()
    page.locator("#cancel-edit").click()
    status(page, "ready")
    assert "新增" not in page.locator("#stats").inner_text()
    change_to_waiting(page, 13)
    # Make the new 14 tiles disagree with the previous 13 in two places.
    page.evaluate("capture.ready.hand[1] = '9p'; capture.count = 14")
    status(page, "ready")
    assert "新增" not in page.locator("#stats").inner_text()
    page.locator("#stop").click()


def change_to_waiting(page, count):
    before = page.evaluate("capture.calls")
    page.evaluate("n => capture.count = n", count)
    status(page, "waiting")
    page.wait_for_function("n => capture.calls >= n + 2", arg=before)


def start_call_scene(page, base_url, *, hold_second=False):
    # A 3p chi consumes 4p, 5p. Both unrestricted top discards (3p and 6p)
    # must be suppressed until the following turn.
    timeline = {}
    after_discard = [tile for tile in AFTER_CHI if tile != "9m"]
    for hand in (BEFORE_CHI, AFTER_CHI, after_discard):
        result = page.request.post(base_url + "api/live/hand", data={"hand": hand})
        assert result.ok
        timeline[str(len(hand))] = result.json()
    timeline["12"] = {"status": "checking", "message": "动画中"}
    page.evaluate(
        """([timeline, hold]) => {
        capture.timeline = timeline;
        capture.count = 13;
        capture.hold = hold ? 2 : 0;
        capture.delayDecision = true;
        const best = document.querySelector('#best');
        new MutationObserver(() => capture.shown.push(best.textContent))
          .observe(best, {childList:true});
    }""",
        [timeline, hold_second],
    )
    page.locator("#share").click()
    status(page, "waiting")
    page.wait_for_function("capture.calls >= 2")


def test_chi_guard_through_animation_hover_recheck_and_next_draw(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url)
    page.evaluate("capture.count = 12")
    page.wait_for_function("document.querySelector('#message').textContent === '动画中'")
    page.evaluate("capture.count = 11")
    page.wait_for_function("!!capture.releaseDecision")
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.releaseDecision()")
    status(page, "ready")
    assert page.locator("#best").inner_text() == "建议打 九万"
    assert "三筒、六筒" in page.locator("#message").inner_text()
    assert "新增" not in page.locator("#stats").inner_text()
    before = page.evaluate("capture.calls")
    page.evaluate("capture.lift = 12")
    page.wait_for_function("n => capture.calls >= n + 2", arg=before)
    assert page.evaluate("capture.decisions") == [{"previous": BEFORE_CHI, "hand": AFTER_CHI}]
    assert set(page.evaluate("capture.shown")) == {"建议打 九万"}
    assert not {"三筒", "六筒"}.intersection(page.locator("#alternatives b").all_inner_texts())
    change_to_waiting(page, 10)
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.count = 11")
    status(page, "ready")
    assert "新增九万" in page.locator("#stats").inner_text()
    assert "未核对食替" in page.locator("#note").inner_text()
    assert page.locator("#best").inner_text() == "建议打 三筒"


def test_late_call_reply_does_not_leak_into_next_turn(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url)
    page.evaluate("capture.count = 11")
    page.wait_for_function("!!capture.releaseDecision")
    page.evaluate("capture.count = 10")
    page.wait_for_function("""() => {
        const c = document.querySelector('#preview');
        return c.getContext('2d').getImageData(620, c.height - 18, 1, 1).data[0] < 50;
    }""")
    page.evaluate("capture.releaseDecision()")
    status(page, "waiting")
    assert not page.evaluate("capture.shown")
    assert page.locator("#hand button").count() == 10


def test_one_waiting_frame_is_not_a_trusted_call_baseline(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url, hold_second=True)
    page.evaluate("capture.count = 11")
    page.wait_for_function("""() => {
        const c = document.querySelector('#preview');
        return c.getContext('2d').getImageData(728, c.height - 18, 1, 1).data[0] < 50;
    }""")
    page.evaluate("capture.release()")
    status(page, "ready")
    assert not page.evaluate("capture.decisions")
    assert "未核对食替" in page.locator("#note").inner_text()


def test_stale_response_freeze_and_network_recovery(sidebar):
    page = sidebar
    page.evaluate("capture.hold = 1")
    page.locator("#share").click()
    page.wait_for_function("!!capture.release")
    page.evaluate("capture.count = 13")
    page.wait_for_function("""() => {
        const c = document.querySelector('#preview');
        return c.getContext('2d').getImageData(781, c.height-18, 1, 1).data[0] < 50;
    }""")
    page.evaluate("capture.release()")
    status(page, "waiting")
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.fail = true; capture.count = 14")
    status(page, "error")
    assert "未响应" in page.locator("#message").inner_text()
    page.evaluate("capture.fail = false")
    status(page, "ready")
    page.evaluate("capture.frozen = true")
    status(page, "checking")
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.frozen = false")
    status(page, "ready")


def test_screenshot_crop_and_invalid_image(sidebar):
    page = sidebar
    upload = page.locator("#image-file")
    upload.set_input_files({"name": "bad.png", "mimeType": "image/png", "buffer": b"broken"})
    status(page, "error")
    image = base64.b64decode(page.evaluate("capture.png()"))
    upload.set_input_files({"name": "mock.png", "mimeType": "image/png", "buffer": image})
    status(page, "ready")
    assert page.locator("#preview").evaluate("c => [c.width, c.height]") == [960, 151]
    page.locator("#band-settings summary").click()
    page.locator("#band-top").evaluate("e => {e.value=80; e.dispatchEvent(new Event('input'))}")
    status(page, "ready")
    assert page.locator("#preview").evaluate("c => c.height") == 108
    page.locator("#reset-band").click()
    status(page, "ready")
    assert page.locator("#preview").evaluate("c => c.height") == 151


def test_pip_preserves_tiles_and_source_across_window_changes(sidebar):
    page = sidebar
    page.locator("#share").click()
    status(page, "ready")
    if not page.evaluate("!!window.documentPictureInPicture"):
        page.locator("#pin").click()
        page.locator("#pin-hint").wait_for()
        return
    with page.context.expect_page() as floating:
        page.locator("#pin").click()
    pip = floating.value
    status(pip, "ready")
    assert pip.locator("#best-tile use").evaluate("node => node.getBBox().width > 0")
    page.evaluate("capture.count = 13")
    status(pip, "waiting")
    pip.locator("#pin").click()
    status(page, "waiting")
    page.evaluate("capture.count = 14")
    status(page, "ready")
    page.locator("#stop").click()
    status(page, "idle")

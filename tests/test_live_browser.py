"""Live sidebar in a disposable browser. Never capture a user tab or read any image files."""

import base64

import pytest

pytestmark = pytest.mark.browser

HAND = "1m 2m 3m 4p 5pr 5p 6s 7s 8s E E W N C".split()
COMPACT = "123m405p678s11347z"
BEFORE_CHI = "1m 3m 6m 8m 9m 3p 4p 5p 6p 6s 8s F F".split()
AFTER_CHI = "1m 3m 6m 8m 9m 3p 6p 6s 8s F F".split()
DEFENSE_HAND = "1m 3m 4m 7m 9m 1p 3p 4p 9p 5sr 8s 9s P E".split()
TABLE = {"indicators": ["4s"], "rivers": [[], ["1m"], [], []], "riichi": [False, True, False, False]}

# Only the camera and recognition boundary are simulated. Frames go through the
# real browser crop, JPEG encoding, stability gate, controls and rendering.
CAPTURE = """
const frame = document.createElement('canvas');
frame.width = 960;
frame.height = 540;
const c = frame.getContext('2d');
const mock = window.capture = {
    lift: 0, count: 14, calls: 0, frozen: false, fail: false, hold: 0, states: [],
    decisions: [], contexts: [], shown: [], masks: [], reads: 0,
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
const copy = CanvasRenderingContext2D.prototype.drawImage;
CanvasRenderingContext2D.prototype.drawImage = function(...args) {
    if (this.canvas.width === 1440 && this.canvas.height === 810) mock.reads++;
    return copy.apply(this, args);
};
window.fetch = async (url, options) => {
    if (url === '/api/live/table') {
        const data = await createImageBitmap(options.body);
        const view = document.createElement('canvas');
        view.width = data.width;
        view.height = data.height;
        const ctx = view.getContext('2d', {willReadFrequently:true});
        copy.call(ctx, data, 0, 0);
        data.close();
        const points = [[8,8], [710,410], [740,135], [310,120], [230,190], [350,400],
                        [1090,400], [740,675], [900,752], [1320,100], [492,105], [948,105], [740,72]];
        const colors = points.map(([x, y]) => ctx.getImageData(x,y,1,1).data[1] > 25);
        mock.masks.push([options.body.type, view.width, view.height, ...colors]);
        const info = mock.context;
        if (mock.delayTable) await new Promise(resolve => {mock.releaseTable = resolve});
        if (mock.failTable) throw new TypeError("Table service offline");
        return Response.json({context: info, ms:mock.tableMs ?? 4, note:info ? '' : '牌河未确认'});
    }
    if (url === '/api/live/hand' && JSON.parse(options.body).context) {
        mock.contexts.push(JSON.parse(options.body));
        if (mock.delayContext) await new Promise(resolve => {mock.releaseContext = resolve});
    }
    if (url === '/api/live/hand' && JSON.parse(options.body).previous) {
        mock.decisions.push(JSON.parse(options.body));
        const response = await real(url, options);
        if (mock.delayDecision) await new Promise(resolve => {mock.releaseDecision = resolve});
        return response;
    }
    if (url !== '/api/live/frame') return real(url, options);
    if (options.body.type !== 'image/jpeg') throw Error('Expected an encoded crop');
    const result = mock.once ?? mock.timeline?.[mock.count] ??
        (mock.count === 13 ? mock.waiting : mock.replace ? mock.other : mock.ready);
    mock.once = null;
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
          .observe(best, {childList:true, characterData:true, subtree:true});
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


def test_single_missed_face_does_not_end_kuikae(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url)
    page.evaluate("capture.delayDecision = false; capture.count = 11")
    status(page, "ready")
    before = page.evaluate("capture.calls")
    page.evaluate("capture.once = capture.timeline[10]; capture.lift = 12")
    page.wait_for_function("n => capture.calls >= n + 3", arg=before)
    status(page, "ready")
    assert "三筒、六筒" in page.locator("#message").inner_text()
    assert set(page.evaluate("capture.shown.filter(Boolean)")) == {"建议打 九万"}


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


def test_manual_public_tiles_and_own_riichi(sidebar):
    page = sidebar
    # Assert the deterministic rule baseline regardless of installed weights.
    page.locator("#model-auto").uncheck()
    page.set_viewport_size({"width": 320, "height": 720})
    page.locator("#edit").click()
    page.locator("#hand-input").fill("13479m1349p089s51z")
    page.locator("#apply-hand").click()
    status(page, "ready")
    assert "东" in page.locator("#best").inner_text()
    page.locator("#edit-table").click()
    page.locator("#indicator-input").fill("8z")
    page.locator("#apply-table").click()
    assert page.locator("#table-error").is_visible()
    page.locator("#indicator-input").fill("4s")
    page.locator("#river-1").fill("1m")
    page.locator("#riichi-1").check()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    with page.expect_request("**/api/live/hand") as req:
        page.locator("#apply-table").click()
    assert req.value.post_data_json == {"hand": DEFENSE_HAND, "context": {**TABLE, "melds": []}}
    page.locator('#table-section[data-used="true"]').wait_for()
    assert "一万" in page.locator("#best").inner_text()
    assert "立直家现物" in page.locator("#reason").inner_text()
    assert "宝牌五索" in page.locator("#note").inner_text()
    page.locator("#edit-table").click()
    page.locator("#riichi-0").check()
    page.locator("#apply-table").click()
    status(page, "checking")
    assert "本人已立直" in page.locator("#message").inner_text()
    assert page.locator("#answer").is_hidden()
    page.locator("#clear-table").click()
    status(page, "ready")
    assert "东" in page.locator("#best").inner_text()
    page.locator("#edit-table").click()
    page.locator("#indicator-input").fill("1111m")
    page.locator("#apply-table").click()
    page.wait_for_function("document.querySelector('#table-hint').innerText.includes('未通过')")
    assert page.locator("#table-facts").is_hidden()
    assert "东" in page.locator("#best").inner_text()
    assert not page.evaluate("capture.reads")


def test_table_crop_is_opt_in_masked_and_falls_back_on_failure(sidebar, base_url):
    page = sidebar
    page.locator("#model-auto").uncheck()
    data = page.request.post(base_url + "api/live/hand", data={"hand": DEFENSE_HAND}).json()
    page.evaluate("([hand,t]) => {capture.ready = hand; capture.context = t}", [data, TABLE])
    page.locator("#share").click()
    status(page, "ready")
    assert not page.locator("#table-auto").is_checked()
    assert not page.evaluate("capture.reads || capture.masks.length")
    page.locator("#table-auto").check()
    page.locator('#table-section[data-used="true"]').wait_for()
    assert page.evaluate("capture.masks[0]") == ["image/jpeg", 1440, 810, *([True] * 3), *([False] * 10)]
    assert "一万" in page.locator("#best").inner_text()
    assert "下家立直" in page.locator("#riichi-seats").inner_text()
    assert "桌面 4 ms" in page.locator("#duration").inner_text()
    page.evaluate("capture.failTable = true")
    page.wait_for_function("document.querySelector('#table-hint').innerText.includes('暂不可用')")
    assert "东" in page.locator("#best").inner_text()
    assert page.locator("#table-facts").is_hidden()
    assert "桌面" not in page.locator("#duration").inner_text()
    page.evaluate("capture.failTable = false; capture.delayTable = true")
    page.wait_for_function("!!capture.releaseTable")
    page.locator("#table-auto").uncheck()
    before = page.evaluate("capture.reads")
    page.evaluate("capture.releaseTable(); capture.count = 13")
    status(page, "waiting")
    assert not page.locator("#table-facts").is_visible()
    assert page.evaluate("capture.reads") == before


def watch_discards(page):
    page.evaluate("""() => {
        const best = document.querySelector('#best');
        new MutationObserver(() => {
            if (best.textContent) capture.shown.push(best.textContent);
        }).observe(best, {childList:true, characterData:true, subtree:true});
    }""")


def test_table_replacement_is_atomic_bounded_and_never_feeds_the_old_context(sidebar):
    page = sidebar
    # Drive the real mask reader independently of the sampler to control
    # exactly which request finishes before a new hand is confirmed.
    page.evaluate("""async () => {
        const {createTable} = await import('./live-table.js');
        const frame = document.createElement('canvas');
        frame.width = 960;
        frame.height = 540;
        window.updates = [];
        window.reader = createTable({
            publish() {}, onTable(data) { updates.push(data.context?.indicators[0] ?? null); },
        });
        reader.enable(true);
        window.readTable = (key, tile) => {
            capture.context = {indicators: [tile]};
            if (!reader.needsFrame(key)) throw Error('Expected a new table');
            return reader.inspect(frame, [0, 0, 960, 540, false]);
        };
        await readTable('first', '1s');
        updates.length = 0;
        capture.tableMs = 42;
        await readTable('same', '1s');
        await readTable('changed', '2s');
    }""")
    assert page.evaluate("updates") == ["2s"]
    page.evaluate("""() => {
        capture.delayTable = true;
        window.pending = readTable('slow', '3s');
        if (updates.length !== 1) throw Error('Synchronous clear');
    }""")
    page.wait_for_function("!!capture.releaseTable && updates.length === 2")
    assert page.evaluate("updates") == ["2s", None]
    page.evaluate("async () => {capture.releaseTable(); await pending}")
    assert page.evaluate("updates") == ["2s", None, "3s"]
    page.evaluate("""() => {
        capture.releaseTable = null;
        window.pending = readTable('next', '4s');
        reader.observe(capture.ready);
    }""")
    page.wait_for_function("!!capture.releaseTable")
    assert not page.evaluate("capture.contexts")
    assert page.evaluate("updates.at(-1)") is None
    page.evaluate("async () => {reader.enable(false); capture.releaseTable(); await pending}")
    assert "4s" not in page.evaluate("updates")
    assert not page.evaluate("capture.contexts")


def start_locked_wait(page, *, late_marker=False):
    page.evaluate(
        """delay => {
        capture.context = {
            riichi:[true,true,false,false], indicators:['4s'], rivers:[[],['1m'],[],[]],
        };
        // The extra red five is in the middle of the next hand, beside a regular five.
        capture.waiting.hand = capture.ready.hand.filter(t => t !== '5pr');
        capture.count = 13;
        capture.delayTable = delay;
    }""",
        late_marker,
    )
    page.locator("#table-auto").check()
    page.locator("#share").click()
    status(page, "waiting")
    page.wait_for_function("capture.calls >= 2")
    if late_marker:
        page.wait_for_function("!!capture.releaseTable")
        page.evaluate("capture.delayTable = false; capture.releaseTable()")
    page.wait_for_function("document.querySelector('#riichi-seats').textContent.includes('本人')")
    watch_discards(page)


def expect_locked_draw(page):
    page.evaluate("capture.count = 14")
    page.wait_for_function("""() => document.querySelectorAll('#hand button').length === 14 &&
        (document.querySelector('#best').textContent ||
         document.querySelector('#message').textContent.includes('暂停切牌建议'))""")
    assert page.locator("#answer").is_hidden()
    assert page.locator("#table-facts").is_hidden()
    assert page.locator("#table-section").get_attribute("data-used") == "false"
    assert not page.evaluate("capture.shown")


def test_stable_riichi_wait_holds_through_draw_discard_and_another_draw(sidebar):
    page = sidebar
    start_locked_wait(page, late_marker=True)
    page.evaluate("capture.failTable = true; capture.context = null")
    expect_locked_draw(page)
    page.evaluate("capture.failTable = false")
    change_to_waiting(page, 13)
    # The new table omitted self riichi. Do not show the old safety label or
    # use a previous river even though exactly the same 13 tiles remain.
    page.evaluate("""() => {
        capture.context = {riichi:[false,false,false,false], indicators:['2s']};
        capture.ready = capture.other;
    }""")
    expect_locked_draw(page)
    assert not page.evaluate("capture.contexts")
    page.locator("#table-auto").uncheck()
    status(page, "ready")
    assert "现物" not in page.locator("#reason").inner_text()


@pytest.mark.parametrize("short_read", [True, False])
def test_riichi_transfer_requires_a_stable_wait_and_an_exact_draw(sidebar, short_read):
    page = sidebar
    page.evaluate(
        """hold => {
        capture.context = {riichi:[true,false,false,false]};
        capture.count = 13;
        capture.hold = hold ? 2 : 0;
    }""",
        short_read,
    )
    page.locator("#table-auto").check()
    page.locator("#share").click()
    page.wait_for_function("capture.calls >= 2")
    page.wait_for_function("document.querySelector('#riichi-seats').textContent.includes('本人')")
    if short_read:
        # A single 13-tile observation plus a valid marker is insufficient.
        page.wait_for_function("!!capture.release")
        page.evaluate("capture.context = null; capture.count = 14")
        page.wait_for_function("""() => {
            const c = document.querySelector('#preview');
            return c.getContext('2d').getImageData(781, c.height - 18, 1, 1).data[0] > 200;
        }""")
        page.evaluate("capture.release()")
    else:
        # 13 -> 14 but an existing red five was also replaced.
        page.evaluate("capture.context = null; capture.ready = capture.other; capture.count = 14")
    status(page, "ready")
    assert "新增" not in page.locator("#stats").inner_text()
    assert not page.evaluate("capture.contexts")


@pytest.mark.parametrize("release", ["hand", "manual", "source"])
def test_waiting_riichi_lock_does_not_leak_into_other_hands_or_modes(sidebar, release):
    page = sidebar
    start_locked_wait(page)
    page.evaluate("capture.context = null")
    expect_locked_draw(page)
    if release == "manual":
        page.locator("#edit-table").click()
        page.locator("#indicator-input").fill("2s")
        page.locator("#apply-table").click()
        page.wait_for_function("document.querySelector('#table-state').textContent === '手动已计入'")
    else:
        if release == "source":
            page.locator("#stop").click()
            page.evaluate("capture.count = 13; capture.calls = 0")
            page.locator("#share").click()
            page.wait_for_function("capture.calls >= 2")
        else:
            page.evaluate("""() => {
                capture.ready = capture.other;
                capture.waiting.hand = capture.other.hand.slice(0,-1);
            }""")
            change_to_waiting(page, 13)
        page.evaluate("capture.count = 14")
    status(page, "ready")
    assert "现物" not in page.locator("#reason").inner_text()
    assert not page.locator("#riichi-seats").inner_text()


def test_own_riichi_holds_through_expiration_and_temporary_missing_marks(sidebar):
    page = sidebar
    page.evaluate("capture.context = {riichi: [true, false, false, false]}")
    page.locator("#table-auto").check()
    page.locator("#share").click()
    page.locator('#table-section[data-used="true"]').wait_for()
    assert page.locator("#answer").is_hidden()
    watch_discards(page)
    page.evaluate("capture.delayTable = true")
    page.wait_for_function("!!capture.releaseTable")
    page.wait_for_function("document.querySelector('#table-hint').textContent.includes('已过期')")
    assert page.locator("#table-facts").is_hidden()
    assert page.locator("#answer").is_hidden()
    page.evaluate("capture.delayTable = false; capture.releaseTable()")
    page.locator('#table-section[data-used="true"]').wait_for()
    # A single unconfirmed negative, then a failed table request, may not
    # restore the ordinary discard for this same locked hand.
    page.evaluate("capture.context = {indicators:['4s'], riichi:[false,false,false,false]}")
    page.wait_for_function("!document.querySelector('#riichi-seats').textContent")
    page.evaluate("capture.failTable = true")
    page.wait_for_function("document.querySelector('#table-hint').textContent.includes('暂不可用')")
    assert not page.evaluate("capture.shown")
    assert page.locator("#answer").is_hidden()
    assert page.locator("#table-section").get_attribute("data-used") == "false"
    page.evaluate("capture.failTable = false; capture.context = null; capture.replace = true")
    status(page, "ready")
    assert "九筒" in page.locator("#hand button").nth(4).get_attribute("aria-label")


def test_manual_riichi_survives_a_bad_hand_frame_and_repeated_hover(sidebar):
    page = sidebar
    page.locator("#share").click()
    status(page, "ready")
    page.locator("#edit-table").click()
    page.locator("#riichi-0").check()
    page.locator("#apply-table").click()
    page.locator('#table-section[data-used="true"]').wait_for()
    watch_discards(page)
    before = page.evaluate("capture.calls")
    page.evaluate("capture.once = {status:'checking', message:'暂时无法识别'}; capture.lift = 12")
    page.wait_for_function("n => capture.calls >= n + 3", arg=before)
    assert page.locator("#answer").is_hidden()
    for lift in (15, 0, 12):
        before = page.evaluate("capture.calls")
        page.evaluate("lift => capture.lift = lift", lift)
        page.wait_for_function("n => capture.calls > n", arg=before)
    assert not page.evaluate("capture.shown")
    assert page.locator("#clear-table").is_visible()
    page.locator("#clear-table").click()
    status(page, "ready")
    assert page.locator("#table-section").get_attribute("data-used") == "false"


@pytest.mark.parametrize("failure", ["network", "inventory"])
def test_manual_riichi_cannot_be_released_by_an_invalid_decision(sidebar, failure):
    page = sidebar
    page.locator("#share").click()
    status(page, "ready")
    page.locator("#edit-table").click()
    page.locator("#riichi-0").check()
    if failure == "network":
        page.route("**/api/live/hand", lambda route: route.abort(), times=1)
    else:
        page.locator("#indicator-input").fill("1111m")
    watch_discards(page)
    page.locator("#apply-table").click()
    page.locator("#table-hint").wait_for()
    status(page, "checking")
    assert page.locator("#answer").is_hidden()
    before = page.evaluate("capture.calls")
    page.evaluate("capture.lift = 12")
    page.wait_for_function("n => capture.calls > n", arg=before)
    assert not page.evaluate("capture.shown")
    assert page.locator("#table-section").get_attribute("data-used") == "false"
    page.locator("#clear-table").click()
    status(page, "ready")


def test_confirmed_melds_combine_with_table_keep_kuikae_and_allow_manual_override(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url)
    page.evaluate("""() => {
        capture.delayDecision = false;
        capture.context = {indicators:['1m'], melds:[]};
        capture.timeline[11].detected_melds = ['3p','4p','5p'];
    }""")
    page.locator("#table-auto").check()
    page.evaluate("capture.count = 11")
    page.locator('#table-section[data-used="true"]').wait_for()
    assert page.evaluate("capture.contexts.at(-1)") == {
        "hand": AFTER_CHI,
        "previous": BEFORE_CHI,
        "context": {"indicators": ["1m"], "melds": ["3p", "4p", "5p"]},
    }
    assert "本人副露 3 张" in page.locator("#meld-count").inner_text()
    assert "三筒、六筒" in page.locator("#message").inner_text()
    page.locator("#edit-table").click()
    assert page.locator("#meld-input").input_value() == "345p"
    page.locator("#meld-input").fill("456p")
    page.locator("#apply-table").click()
    page.wait_for_function("document.querySelector('#table-state').textContent === '手动已计入'")
    assert not page.locator("#table-auto").is_checked()
    before = page.evaluate("capture.calls")
    page.evaluate("capture.lift = 12")
    page.wait_for_function("n => capture.calls > n", arg=before)
    assert page.evaluate("capture.contexts.at(-1).context.melds") == ["4p", "5p", "6p"]
    assert not {"建议打 三筒", "建议打 六筒"}.intersection(page.evaluate("capture.shown"))
    change_to_waiting(page, 10)
    assert page.locator("#table-facts").is_hidden()
    assert page.locator("#clear-table").is_hidden()


def test_melds_require_two_consecutive_live_frames_and_discard_late_results(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url)
    page.evaluate("capture.delayDecision = false; capture.count = 11")
    status(page, "ready")
    page.evaluate("""() => {
        capture.once = {...capture.timeline[11], detected_melds: ['4p','5p','6p']};
        capture.timeline[11].detected_melds = ['3p','4p','5p'];
        capture.hold = capture.calls + 3;
    }""")
    page.locator("#table-auto").check()
    page.wait_for_function("!!capture.release")
    assert not page.evaluate("capture.contexts.length")
    assert page.locator("#meld-count").is_hidden()
    page.evaluate("capture.release()")
    page.locator('#table-section[data-used="true"]').wait_for()
    assert page.evaluate("capture.contexts.map(x => x.context)") == [{"melds": ["3p", "4p", "5p"]}]
    assert "三筒、六筒" in page.locator("#message").inner_text()
    # Missing detections must invalidate the previous group, even if the
    # concealed tiles are unchanged and the last table response is still valid.
    page.evaluate("capture.timeline[11].detected_melds = []; capture.lift = 12")
    page.locator("#meld-count").wait_for(state="hidden")
    assert page.locator("#table-section").get_attribute("data-used") == "false"
    assert "三筒、六筒" in page.locator("#message").inner_text()
    page.evaluate("""() => {
        capture.delayContext = true;
        capture.timeline[11].detected_melds = ['3p','4p','5p'];
        capture.lift = 0;
    }""")
    page.wait_for_function("!!capture.releaseContext")
    page.locator("#table-auto").uncheck()
    page.evaluate("capture.releaseContext()")
    change_to_waiting(page, 10)
    assert page.locator("#table-facts").is_hidden()
    assert not {"建议打 三筒", "建议打 六筒"}.intersection(page.evaluate("capture.shown"))


@pytest.mark.parametrize("stalled_encoder", [False, True])
def test_screenshot_melds_are_single_frame_and_never_used_without_opt_in(
    sidebar, base_url, stalled_encoder
):
    page = sidebar
    data = page.request.post(base_url + "api/live/hand", data={"hand": AFTER_CHI}).json()
    data["detected_melds"] = ["3p", "4p", "5pr"]
    page.evaluate("v => capture.ready = v", data)
    image = base64.b64decode(page.evaluate("capture.png()"))
    if stalled_encoder:
        page.evaluate("HTMLCanvasElement.prototype.toBlob = function() {}")
    page.locator("#image-file").set_input_files(
        {"name": "mock.png", "mimeType": "image/png", "buffer": image}
    )
    status(page, "ready")
    assert not page.evaluate("capture.contexts.length || capture.reads")
    assert page.locator("#meld-count").is_hidden()
    page.locator("#table-auto").check()
    page.locator('#table-section[data-used="true"]').wait_for()
    assert page.evaluate("capture.contexts.at(-1).context") == {"melds": data["detected_melds"]}
    page.wait_for_function("capture.masks.length === 1")
    assert page.evaluate("capture.masks[0][0]") == "image/jpeg"
    assert page.evaluate("capture.calls") == 2
    page.locator("#edit-table").click()
    assert page.locator("#meld-input").input_value() == "340p"
    page.locator("#cancel-table").click()
    page.locator("#table-auto").uncheck()
    assert page.locator("#meld-count").is_hidden()
    assert page.locator("#table-state").inner_text() == "仅手牌"
    assert page.locator("#table-section").get_attribute("data-used") == "false"


@pytest.mark.parametrize("count", [10, 7, 4, 1])
def test_waiting_melds_are_reviewable_but_never_applied_to_next_hand(sidebar, base_url, count):
    page = sidebar
    timeline = {}
    for size in (count, count + 1):
        reply = page.request.post(base_url + "api/live/hand", data={"hand": AFTER_CHI[:size]})
        assert reply.ok
        timeline[str(size)] = reply.json()
    timeline[str(count)]["detected_melds"] = ["3p", "4p", "5p"]
    page.evaluate(
        "([data, n]) => {capture.timeline = data; capture.count = n; capture.hold = 2}",
        [timeline, count],
    )
    page.locator("#table-auto").check()
    page.locator("#share").click()
    page.wait_for_function("!!capture.release")
    status(page, "waiting")
    assert page.locator("#meld-count").is_hidden()
    page.evaluate("capture.release()")
    page.locator("#meld-count").wait_for()
    assert page.locator("#meld-count").inner_text() == "本人副露 3 张"
    assert page.locator("#table-section").get_attribute("data-used") == "false"
    assert page.locator("#answer").is_hidden()
    page.locator("#edit-table").click()
    assert page.locator("#meld-input").input_value() == "345p"
    assert page.locator("#apply-table").is_disabled()
    page.locator("#cancel-table").click()
    page.evaluate("capture.count++")
    status(page, "ready")
    assert page.locator("#meld-count").is_hidden()
    assert page.locator("#table-section").get_attribute("data-used") == "false"
    assert not page.evaluate("capture.contexts")


def test_table_context_keeps_kuikae_guard_and_rejects_stale_data(sidebar, base_url):
    page = sidebar
    start_call_scene(page, base_url)
    page.evaluate("capture.delayDecision = false; capture.context = {indicators:['1m']}")
    page.locator("#table-auto").check()
    page.evaluate("capture.count = 11")
    status(page, "ready")
    page.locator('#table-section[data-used="true"]').wait_for()
    assert page.evaluate("capture.decisions.at(-1)") == {
        "hand": AFTER_CHI,
        "previous": BEFORE_CHI,
        "context": {"indicators": ["1m"]},
    }
    assert "三筒、六筒" in page.locator("#message").inner_text()
    assert not {"建议打 三筒", "建议打 六筒"}.intersection(page.evaluate("capture.shown"))
    page.evaluate("capture.context = null; capture.count = 10")
    status(page, "waiting")
    page.wait_for_function("document.querySelector('#table-hint').innerText.includes('未确认')")
    assert page.locator("#table-facts").is_hidden()
    assert page.locator("#answer").is_hidden()


def test_table_refreshes_on_new_recognition_even_if_pixel_change_looks_like_hover(sidebar):
    page = sidebar
    page.evaluate("data => {capture.context = data}", TABLE)
    page.locator("#table-auto").check()
    page.locator("#share").click()
    page.locator('#table-section[data-used="true"]').wait_for()
    old = page.evaluate("capture.masks.length")
    # Only a small vertical pixel displacement. A different hand is confirmed
    # by the reader, so the previous table cannot carry to the new decision.
    page.evaluate("""() => {
        capture.ready = capture.other;
        capture.lift = 12;
        capture.context = null;
    }""")
    page.wait_for_function("n => capture.masks.length > n", arg=old)
    page.wait_for_function("document.querySelector('#table-hint').innerText.includes('未确认')")
    status(page, "ready")
    assert "九筒" in page.locator("#hand button").nth(4).get_attribute("aria-label")
    assert page.locator("#table-facts").is_hidden()
    assert "立直家现物" not in page.locator("#reason").inner_text()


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
    page.evaluate("t => capture.context = t", TABLE)
    page.locator("#table-auto").check()
    page.locator("#share").click()
    status(page, "ready")
    page.locator('#table-section[data-used="true"]').wait_for()
    if not page.evaluate("!!window.documentPictureInPicture"):
        page.locator("#pin").click()
        page.locator("#pin-hint").wait_for()
        return
    with page.context.expect_page() as floating:
        page.locator("#pin").click()
    pip = floating.value
    status(pip, "ready")
    pip.wait_for_function("document.styleSheets.length > 0")
    assert pip.locator("#best-tile use").evaluate("node => node.getBBox().width > 0")
    for width in (320, 360, 390, 410):
        pip.set_viewport_size({"width": width, "height": 760})
        pip.wait_for_function("width => innerWidth === width", arg=width)
        assert pip.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        assert pip.locator("#preview").evaluate(
            "node => node.getBoundingClientRect().bottom <= innerHeight"
        )
        assert "下家立直" in pip.locator("#riichi-seats").inner_text()
    page.evaluate("capture.count = 13")
    status(pip, "waiting")
    pip.locator("#pin").click()
    status(page, "waiting")
    page.evaluate("capture.count = 14")
    status(page, "ready")
    page.locator("#stop").click()
    status(page, "idle")

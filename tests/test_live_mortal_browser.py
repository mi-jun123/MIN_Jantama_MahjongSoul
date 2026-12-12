"""Full local path from isolated capture through the live controller to ONNX."""

import pytest
from test_live_actions import change_buttons, hand_result, headline, start_scene
from test_live_browser import DEFENSE_HAND, TABLE, status
from test_live_browser import sidebar as sidebar
from test_live_mortal import BOARD, CHI, PON, TENPAI

from quehun.mortal.artifacts import POLICY, model_dir

pytestmark = pytest.mark.browser

TRACE = """
() => {
    const post = window.fetch;
    capture.evidence = [];
    window.fetch = async (url, options) => {
        if (url === '/api/live/mortal' && options?.method === 'POST') {
            capture.evidence.push(JSON.parse(options.body));
            if (capture.offline) throw new TypeError("No network");
            const response = await post(url, options);
            if (!capture.delayModel) return response;
            const data = await response.json();
            await new Promise(resolve => {capture.releaseModel = resolve});
            return Response.json(data);
        }
        if (url === '/api/live/table' && capture.positions) {
            const data = await (await post(url, options)).json();
            return Response.json({...data, river_slots:capture.positions});
        }
        return post(url, options);
    };
}
"""


@pytest.fixture
def page(sidebar):
    sidebar.locator("#model-auto").wait_for()
    assert sidebar.locator("#model-auto").is_checked()
    assert not sidebar.locator("#table-auto").is_checked()
    sidebar.evaluate(TRACE)
    return sidebar


@pytest.fixture
def real(page):
    if not (model_dir() / POLICY.filename).is_file():
        pytest.skip("Install the optional verified weights")
    page.wait_for_function("document.getElementById('model-state').textContent === '就绪'")
    return page


def model(page, label):
    page.wait_for_function("s => document.getElementById('model-state').textContent === s", arg=label)
    assert page.locator("#model-state").is_visible()


def manual(page):
    page.locator("#edit").click()
    page.locator("#hand-input").fill("13479m1349p089s51z")
    page.locator("#apply-hand").click()


@pytest.mark.model
def test_neural_override_and_opt_out_work_without_a_second_capture(real):
    page = real
    manual(page)
    model(page, "模型舍牌")
    assert "白" in page.locator("#best").inner_text()
    assert "仅手牌" in page.locator("#model-note").inner_text()
    assert "ms" in page.locator("#model-ms").inner_text()
    assert page.evaluate("capture.evidence") == [
        {"kind": "discard", "hand": DEFENSE_HAND, "available": []}
    ]
    assert not page.evaluate("capture.reads")
    position = page.locator("#model-auto").bounding_box()
    page.locator("#model-auto").uncheck()
    model(page, "仅规则")
    assert "东" in page.locator("#best").inner_text()
    assert page.locator("#model-ms").is_hidden()
    page.locator("#model-auto").check()
    model(page, "模型舍牌")
    assert "白" in page.locator("#best").inner_text()
    assert position == page.locator("#model-auto").bounding_box()
    assert page.evaluate("capture.evidence.length") == 2


@pytest.mark.model
def test_manual_board_fields_and_point_check_do_not_enlarge_capture(real):
    page = real
    page.set_viewport_size({"width": 320, "height": 720})
    manual(page)
    model(page, "模型舍牌")
    page.locator("#edit-table").click()
    page.locator("#scores").fill("25000 25000 25001 25000")
    page.locator("#apply-table").click()
    assert "整百" in page.locator("#table-error").inner_text()
    page.locator("#scores").fill("26000，18000 24000 32000")
    page.locator("#remaining").fill("0")
    page.locator("#kyoku").fill("4")
    page.locator("#round-wind").select_option("S")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#apply-table").click()
    page.locator('#table-section[data-used="true"]').wait_for()
    model(page, "模型舍牌")
    ctx = page.evaluate("capture.evidence.at(-1).context")
    assert ctx["scores"] == [26000, 18000, 24000, 32000]
    assert ctx["kyoku"] == 4 and ctx["remaining"] == 0
    assert "余0" in page.locator("#table-hint").inner_text()
    page.locator("#edit-table").click()
    assert page.locator("#remaining").input_value() == "0"
    assert page.locator("#scores").input_value() == "26000 18000 24000 32000"
    assert not page.evaluate("capture.reads")


def test_model_failure_does_not_take_down_manual_correction_or_sharing(page):
    page.evaluate("capture.offline = true")
    manual(page)
    model(page, "规则建议")
    status(page, "ready")
    assert "东" in page.locator("#best").inner_text()
    assert "暂不可用" in page.locator("#model-note").inner_text()
    page.locator("#share").click()
    status(page, "ready")
    assert page.locator("#answer").is_visible()
    page.locator("#stop").click()
    status(page, "idle")
    assert page.locator("#answer").is_hidden()
    assert page.locator("#model-ms").is_hidden()


@pytest.mark.model
def test_real_live_draw_and_table_evidence_retire_with_the_hand(real, base_url):
    page = real
    before = hand_result(page, base_url, DEFENSE_HAND[:-1])
    after = hand_result(page, base_url, DEFENSE_HAND)
    ctx = {**BOARD, **TABLE}
    page.evaluate(
        """([before,after,ctx]) => {
        capture.count=13; capture.waiting=before; capture.ready=after;
        capture.context=ctx; capture.positions=[[],[2],[],[]];
    }""",
        [before, after, ctx],
    )
    page.locator("#table-auto").check()
    page.locator("#share").click()
    page.wait_for_function("capture.calls >= 3")
    assert not page.evaluate("capture.evidence.length")
    page.evaluate("capture.count=14")
    model(page, "模型舍牌")
    page.locator('#table-section[data-used="true"]').wait_for()
    assert "一万" in page.locator("#best").inner_text()
    assert "现物" in page.locator("#reason").inner_text()
    request = page.evaluate("capture.evidence.at(-1)")
    assert request["context"] == {**ctx, "river_slots": [[], [2], [], []]}
    assert request["drawn"] == "E" and request["hand"] == DEFENSE_HAND
    assert "本人25000" in page.locator("#table-hint").inner_text()
    page.evaluate("capture.count=13")
    status(page, "waiting")
    assert page.locator("#answer").is_hidden()
    assert page.locator("#model-ms").is_hidden()
    page.locator("#stop").click()
    status(page, "idle")


@pytest.mark.model
@pytest.mark.parametrize(
    ("tiles", "button", "offered", "label", "title", "remaining"),
    [
        (CHI, "chi", "5s", "模型吃牌", "建议吃", 54),
        (PON, "pon", "C", "模型碰牌", "建议碰", 20),
        (PON, "pon", "C", "模型过牌", "建议过", 54),
    ],
)
def test_confirmed_reaction_is_not_the_forecast(
    real, base_url, tiles, button, offered, label, title, remaining
):
    page = real
    start_scene(page, base_url, tiles, [], model=True)
    page.evaluate(
        """([tile,board]) => {
        capture.context={...board, rivers:[[],[],[],[tile]]};
        capture.positions=[[],[],[],[2]];
        capture.offer={seat:3,tile};
    }""",
        [offered, {**BOARD, "remaining": remaining}],
    )
    assert not page.evaluate("capture.evidence.length")
    change_buttons(page, [button])
    model(page, label)
    headline(page, title)
    request = page.evaluate("capture.evidence.at(-1)")
    assert request["kind"] == "call" and request["offered"] == offered
    assert request["in_river"] and request["available"] == [button]
    assert request["context"]["river_slots"][3] == [2]
    change_buttons(page, ["win", button])
    headline(page, "优先核对和牌")
    assert page.locator("#model-ms").is_hidden()


@pytest.mark.model
def test_live_riichi_is_confirmed_against_current_turn_only(real, base_url):
    page = real
    hand = hand_result(page, base_url, TENPAI)
    page.evaluate(
        """([hand,ctx]) => {capture.ready = {...hand,prompts:['riichi']}; capture.context=ctx}""",
        [hand, BOARD],
    )
    page.locator("#table-auto").check()
    page.locator("#share").click()
    model(page, "模型立直")
    assert "北" in page.locator("#best").inner_text()
    assert "建议立直" in page.locator("#riichi-hint").inner_text()
    assert page.evaluate("capture.evidence.at(-1).available") == ["riichi"]
    page.evaluate("capture.ready.prompts=[];capture.lift=12")
    page.wait_for_function("document.getElementById('riichi-hint').textContent.includes('若已点')")
    assert "北" in page.locator("#best").inner_text()
    page.evaluate("capture.count=13")
    status(page, "waiting")
    assert page.locator("#riichi-hint").is_hidden()


@pytest.mark.model
def test_late_model_cannot_restore_a_discard_after_transition(real, base_url):
    page = real
    page.evaluate(
        """hand => {capture.ready=hand;capture.delayModel=true}""",
        hand_result(page, base_url, DEFENSE_HAND),
    )
    page.locator("#share").click()
    page.wait_for_function("!!capture.releaseModel")
    status(page, "ready")
    model(page, "规则建议")
    assert "东" in page.locator("#best").inner_text()
    page.evaluate("capture.count=13")
    status(page, "waiting")
    page.evaluate("""async () => {
        capture.releaseModel();
        await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
    }""")
    assert page.locator("#answer").is_hidden()
    assert page.locator("#model-ms").is_hidden()

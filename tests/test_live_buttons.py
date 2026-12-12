"""Measure real sidebar controls while supplying deterministic states, without capture."""

import pytest

pytestmark = pytest.mark.browser

SOURCE = """
export function createSource({onState, onTable, canvas}) {
  canvas.width = 1440;
  canvas.height = 227;
  const hand = '1m 2m 3m 2p 3p 4p 3s 4s E E 9m 6m 7m'.split(' ');
  window.showState = patch => onState({
    source: 'live', sharing: true, status: 'waiting', hand, candidates: [],
    message: '已识别 13 张，等待摸牌或鸣牌。', ...patch,
  });
  function setTable(enabled) {
    onTable({enabled, manual:false, used:false, context:enabled ? {indicators:['8m']} : null});
  }
  return {
    setTable,
    pause() {},
    manual(tiles) { window.showState({source:'manual', hand:tiles}); },
    resume() { window.showState(); },
  };
}
"""


@pytest.fixture
def sidebar(browser, base_url):
    page = browser.new_page()
    page.route(
        "**/live-source.js", lambda route: route.fulfill(body=SOURCE, content_type="text/javascript")
    )
    page.goto(base_url + "live.html", wait_until="networkidle")
    yield page
    page.close()


def boxes(page, selector):
    return page.locator(selector).evaluate_all("""nodes => nodes.map(el => {
      const {x,y,width,height} = el.getBoundingClientRect();
      return [x + scrollX, y + scrollY, width, height];
    })""")


def test_controls_stay_in_place_during_decisions_warnings_and_correction(sidebar, base_url):
    page = sidebar
    hand = "1m 2m 3m 2p 3p 4p 3s 4s E E 9m 6m 7m 8m".split()
    # Tenpai, dora discard, partial safety and furiten together make a long alert.
    context = {
        "indicators": ["8m"],
        "rivers": [["2s"], ["9m"], ["9m"], ["3m"]],
        "riichi": [False, True, True, True],
    }
    plain, warning = [
        page.request.post(base_url + "api/live/hand", data={"hand": hand, "context": t}).json()
        for t in (None, context)
    ]
    controls = "#pin,#stop,#upload,#edit,#table-auto,#edit-table"
    slots = "#hand button:nth-child(-n+13)"
    for width, height, floating in [
        (410, 550, True),
        (360, 500, True),
        (320, 550, True),
        (960, 800, False),
    ]:
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate(
            """floating => {
            document.body.classList.toggle('floating', floating);
            document.querySelector('#pin span').textContent = floating ? '移回网页' : '置顶';
            showState();
            window.scrollTo(0,0);
        }""",
            floating,
        )
        anchors, tiles = boxes(page, controls), boxes(page, slots)
        assert len(anchors) == 6 and len(tiles) == 13
        assert all(w > 0 and h > 0 and y + h <= height for _, y, w, h in anchors)
        page.locator("#hand button").nth(3).hover()
        assert boxes(page, slots) == tiles
        page.locator("#table-auto").check()
        for state in (
            {"status": "checking", "message": "正在核对手牌…"},
            {"prompts": ["chi", "pon"]},
            plain,
            {**warning, "added": "8m"},
        ):
            page.evaluate("state => showState(state)", state)
            assert boxes(page, controls) == anchors, (
                width,
                state["status"] if "status" in state else state,
            )
            assert boxes(page, slots) == tiles
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth && scrollY === 0")
        assert "振听" in page.locator("#riichi-hint").inner_text()
        assert page.evaluate("""() => {
            const text = document.querySelector('#riichi-hint').getBoundingClientRect();
            const stop = document.querySelector('#stop').getBoundingClientRect();
            return text.bottom <= stop.top && text.right <= innerWidth;
        }""")
        page.locator("#edit").click()
        assert boxes(page, slots) == tiles
        assert boxes(page, "#stop,#upload") == anchors[1:3]
        page.locator("#hand button").nth(4).click()
        assert boxes(page, slots) == tiles
        page.locator("#cancel-edit").click()
        assert page.evaluate("scrollY === 0")
        assert boxes(page, controls) == anchors
        page.locator("#table-auto").uncheck()
        assert boxes(page, controls) == anchors


def test_manual_correction_and_resume_leave_shared_controls_anchored(sidebar):
    page = sidebar
    ids = "#pin,#stop,#upload,#edit,#table-auto,#edit-table,#hand button"
    for width, height in ((410, 550), (320, 500), (960, 800)):
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("""() => {
            document.body.classList.toggle('floating', innerWidth < 500);
            showState();
            scrollTo(0,0);
        }""")
        anchors = boxes(page, ids)
        page.locator("#edit").click()
        assert page.locator("#upload").is_disabled()
        page.locator("#apply-hand").click()
        assert page.locator("#resume").is_visible()
        assert boxes(page, ids) == anchors
        assert page.evaluate("""() => {
            const [count,resume,edit] = ['hand-count','resume','edit']
              .map(id => document.getElementById(id).getBoundingClientRect());
            return count.right < resume.left && resume.right < edit.left && scrollY === 0;
        }""")
        page.locator("#resume").click()
        assert page.locator("#resume").is_hidden()
        assert boxes(page, ids) == anchors
        page.locator("#edit-table").click()
        page.locator("#cancel-table").click()
        assert page.evaluate("scrollY === 0")
        assert boxes(page, ids) == anchors


def test_palette_does_not_move_on_hover_replacement_or_validation_error(sidebar):
    page = sidebar
    page.set_viewport_size({"width": 410, "height": 550})
    page.evaluate("document.body.className = 'floating'; showState()")
    page.locator("#hand button").first.click()
    palette = "#palette button"
    before = boxes(page, palette)
    assert len(before) == 37
    page.locator(palette).first.hover()
    assert boxes(page, palette) == before
    page.locator(palette).nth(1).click()
    assert boxes(page, palette) == before
    page.locator("#hand-input").fill("5555m")
    assert page.locator("#edit-error").is_visible()
    assert boxes(page, palette) == before
    page.locator("#clear-hand").click()
    assert boxes(page, palette) == before

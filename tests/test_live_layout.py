"""Floating sidebar rendering under repeated, asynchronous table updates."""

import pytest

pytestmark = pytest.mark.browser

# Drive the real renderer in a disposable browser without any capture device.
SOURCE = """
export function createSource({onState, onTable, canvas}) {
  canvas.width = 1440;
  canvas.height = 227;
  const hand = '1m 2m 3m 4p 5pr 5p 6s 7s 8s E E W N'.split(' ');
  const table = {
    enabled: true, manual: false, used: false, tableMs: 45,
    note: '只计入认出的河牌，立直请核对。',
    context: {indicators: ['9m'], rivers: [['E'], ['P', '9s'], ['1m'], ['3m']]},
  };
  window.updateTable = changes => onTable({...structuredClone(table), ...changes});
  window.updateHand = changes => onState({
    source: 'live', sharing: true, status: 'waiting', hand, candidates: [],
    message: '已识别 13 张，等待摸牌或鸣牌。', ms: 5, ...changes,
  });
  return {};
}
"""


@pytest.fixture
def floating(browser, base_url):
    page = browser.new_page(viewport={"width": 410, "height": 550})
    page.route(
        "**/live-source.js", lambda route: route.fulfill(body=SOURCE, content_type="text/javascript")
    )
    page.goto(base_url + "live.html", wait_until="networkidle")
    page.evaluate("""() => {
        document.body.className = 'floating';
        document.querySelector('#pin span').textContent = '移回网页';
        updateHand();
        updateTable();
    }""")
    yield page
    page.close()


def test_waiting_recheck_updates_only_the_changed_field(floating):
    page = floating
    writes = page.evaluate("""() => {
      const observer = new MutationObserver(() => {});
      for (const id of ['table-section', 'hand', 'duration']) {
        observer.observe(document.getElementById(id), {
          subtree:true, attributes:true, childList:true, characterData:true
        });
      }
      function changed() {
        return observer.takeRecords().map(m => (m.target.parentElement.closest('[id]')?.id || '')
          + '/' + (m.target.id || m.target.nodeName));
      }
      updateTable();
      updateHand();
      const same = changed();
      updateTable({tableMs: 46});
      const timer = changed();
      updateTable({tableMs: 46, context: {
        indicators:['9m'], rivers:[['E'],['P','9s'],['1m'],['3m','1p']]
      }});
      return [same, timer, changed()];
    }""")
    assert writes[0] == []
    assert len(writes[1]) == 1 and "duration" in writes[1][0]
    assert len(writes[2]) == 1 and "river-count" in writes[2][0]
    assert "6 张" in page.locator("#river-count").inner_text()


def test_auto_check_preserves_geometry_without_retaining_old_facts(floating):
    page = floating
    for width, height in [(360, 500), (410, 550)]:
        page.set_viewport_size({"width": width, "height": height})
        boxes = page.evaluate("""() => {
          const bounds = () => ['#table-section','#preview'].map(selector => {
            const {x,y,width,height} = document.querySelector(selector).getBoundingClientRect();
            return [x,y,width,height];
          });
          updateHand();
          updateTable();
          const waiting = bounds();
          updateTable({context:null, note:'', tableMs:null});
          const missing = bounds();
          updateHand({status:'checking', hand:[], message:'正在识别手牌…'});
          return [waiting, missing, bounds()];
        }""")
        assert boxes[0] == boxes[1] == boxes[2]
        assert page.locator("#table-facts").is_hidden()
        assert not page.locator("#indicators .pai").count()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_new_riichi_and_changed_highlight_do_not_replace_unchanged_tiles(floating, base_url):
    page = floating
    hand = "1m 3m 4m 7m 9m 1p 3p 4p 9p 5sr 8s 9s P E".split()
    table = {"indicators": ["9m"], "rivers": [[], ["1m"], [], []], "riichi": [False, True, False, False]}
    before, after = [
        page.request.post(base_url + "api/live/hand", data={"hand": hand, "context": ctx}).json()
        for ctx in (None, table)
    ]
    page.set_viewport_size({"width": 360, "height": 500})
    assert page.evaluate(
        """([before,after,context]) => {
      updateHand(before);
      const tiles = [...document.querySelectorAll('#hand .pai, #indicators .pai')];
      updateTable({context, used:true});
      updateHand(after);
      return tiles.length === 15 && tiles.every(t => t.isConnected);
    }""",
        [before, after, table],
    )
    assert page.locator("#best").inner_text() == "建议打 一万"
    assert page.locator("#riichi-seats").inner_text() == "下家立直"
    assert page.locator("#table-section").evaluate(
        "el => el.getBoundingClientRect().bottom <= innerHeight"
    )
    page.evaluate("updateHand({status:'checking', message:'本人已立直，暂停切牌建议。'})")
    assert page.locator("#answer").is_hidden()
    assert not page.locator("#hand .suggested").count()

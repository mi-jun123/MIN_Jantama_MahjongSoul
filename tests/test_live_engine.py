"""Exercise the browser decision controller with a virtual clock and no server."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "quehun" / "web" / "live-engine.js"
HAND = "2m 3m 4m 5mr 5m 6m 7m 1p 2p 3p 9m C C".split()
DRAW = [*HAND, "E"]
RULE = {"index": 13, "tile": "E", "improvements": [], "reason": "规则"}
PICK = {"index": 3, "tile": "5mr", "improvements": [{"tile": "C", "count": 2}], "reason": "模型"}
READY = {
    "source": "live",
    "sharing": True,
    "status": "ready",
    "hand": DRAW,
    "candidates": [RULE],
    "riichi_advice": {"action": "hold", "discard": "E", "reason": "暂缓"},
    "call_limits": [],
    "note": "手牌提示",
    "ms": 12,
    "added": "E",
}
DISCARD = {"kind": "discard", "hand": DRAW, "drawn": "E", "context": {"indicators": ["7p"]}}
INFO = {"engine": "mortal", "note": "画面估计", "ms": 8}
RESULT = {**INFO, "candidates": [PICK], "riichi_advice": None}
PASS = {"action": "pass", "offered": "5m", "seat": 3, "discard": None, "consumed": [], "reason": "过"}
PON = {**PASS, "action": "pon", "consumed": ["5mr", "5m"], "discard": "9m"}
CHI = {**PASS, "action": "chi", "consumed": ["3m", "4m"], "discard": "6m"}
WAIT = {"status": "waiting", "hand": HAND, "prompts": ["chi", "pon"], "call_advice": PASS}
CALL = {"kind": "call", "hand": HAND, "offered": "5m", "seat": 3, "available": ["chi", "pon"]}

HARNESS = """
async () => {
    const {createLiveEngine} = await import('./live-engine.js');
    window.requests = [];
    window.shown = [];
    window.engine = createLiveEngine({render: state => shown.push(state)});
    // Intentionally deliver replies even after abort, like a body already in flight.
    window.fetch = (url, options) => new Promise((resolve, reject) => {
        requests.push({url, options, resolve, reject});
    });
    window.answer = (i, data, ok = true) => {
        requests[i].resolve({ok, json: async () => data});
    };
}
"""


@pytest.fixture
def tab(browser):
    with browser.new_context() as context:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", lambda route: route.abort())
        page.route(
            "http://localhost/test",
            lambda route: route.fulfill(content_type="text/html", body="<p>test"),
        )
        page.route(
            "**/live-engine.js",
            lambda route: route.fulfill(content_type="text/javascript", path=SCRIPT),
        )
        start = datetime(2026, 1, 1, tzinfo=UTC)
        page.clock.install(time=start)
        page.goto("http://localhost/test")
        page.clock.pause_at(start + timedelta(seconds=30))
        page.evaluate(HARNESS)
        yield page
        assert not errors


def accept(page, state=READY, evidence=DISCARD):
    page.evaluate("([state,evidence]) => engine.accept(state,evidence)", [state, evidence])


def reply(page, data=RESULT, i=0):
    page.evaluate("([i,data]) => answer(i,data)", [i, data])


def last(page):
    return page.evaluate("JSON.parse(JSON.stringify(shown.at(-1)))")


def test_fast_result_is_the_first_paint_and_merges_latest_unmodified_fields(tab):
    assert tab.evaluate("engine.enabled")
    accept(tab)
    updated = {**READY, "note": "新提示", "ms": 14}
    accept(tab, updated)
    tab.clock.fast_forward(89)
    assert tab.evaluate("shown.length") == 0
    assert tab.evaluate("requests.length") == 1
    assert tab.evaluate("""() => {
        const {url,options:o} = requests[0];
        return [url,o.method,o.credentials,o.cache,JSON.parse(o.body)];
    }""") == ["/api/live/mortal", "POST", "omit", "no-store", DISCARD]
    reply(tab)
    assert last(tab) == {**updated, "candidates": [PICK], "riichi_advice": None, "inference": INFO}
    accept(tab, updated)
    tab.clock.fast_forward(2000)
    assert tab.evaluate("[requests.length, shown.length]") == [1, 1]


def test_rule_grace_and_late_but_still_valid_answer(tab):
    accept(tab)
    tab.clock.fast_forward(90)
    assert last(tab)["candidates"] == [RULE]
    assert last(tab)["inference"]["engine"] == "rules"
    tab.clock.fast_forward(1309)
    reply(tab, {**INFO, "candidates": [RULE, PICK]})
    assert last(tab) == {**READY, "candidates": [RULE, PICK], "inference": INFO}


@pytest.mark.parametrize("throttled", [False, True])
def test_absolute_deadline_also_applies_if_the_openers_timer_was_throttled(tab, throttled):
    accept(tab)
    if throttled:
        tab.evaluate("""() => {
            const old = performance.now();
            Object.defineProperty(performance, 'now', {value: () => old + 1500});
        }""")
    else:
        tab.clock.fast_forward(1400)
    reply(tab)
    assert tab.evaluate("requests[0].options.signal.aborted")
    assert "超时" in last(tab)["inference"]["note"]
    assert last(tab)["candidates"] == [RULE]
    tab.clock.fast_forward(2000)
    assert all(s["inference"]["engine"] == "rules" for s in tab.evaluate("shown"))


@pytest.mark.parametrize("problem", ["offline", "http", "bad-json", "rules"])
def test_unavailable_model_or_explicit_fallback_preserves_rule_decision(tab, problem):
    accept(tab)
    if problem == "offline":
        tab.evaluate("requests[0].reject(new TypeError('network'))")
    elif problem == "http":
        tab.evaluate("answer(0,{},false)")
    elif problem == "bad-json":
        tab.evaluate("requests[0].resolve({ok:true,json:async()=>{throw SyntaxError()}})")
    else:
        reply(tab, {**RESULT, "engine": "rules", "note": "仅有一种舍牌"})
    state = last(tab)
    info = state.pop("inference")
    assert state == READY
    assert info["engine"] == "rules" and info["note"]
    if problem == "rules":
        assert info == {"engine": "rules", "note": "仅有一种舍牌", "ms": 8}


def test_disable_reenable_and_edit_cancel_each_invalidate_pending_work(tab):
    accept(tab)
    tab.evaluate("engine.enable(false);engine.enable(false)")
    assert not tab.evaluate("engine.enabled")
    assert last(tab)["inference"]["note"] == "已关闭 Mortal"
    assert tab.evaluate("requests[0].options.signal.aborted")
    accept(tab, WAIT, CALL)
    tab.evaluate("engine.enable(true);engine.enable(true)")
    assert tab.evaluate("requests.length") == 2
    assert tab.evaluate("JSON.parse(requests[1].options.body)") == CALL
    saved = tab.evaluate("shown.length")
    tab.evaluate("engine.cancel();engine.enable(false);engine.enable(true)")
    reply(tab)
    reply(tab, {**INFO, "advice": CHI}, 1)
    tab.clock.fast_forward(2000)
    assert tab.evaluate("[requests.length,shown.length]") == [2, saved]
    accept(tab)
    assert tab.evaluate("requests.length") == 3


@pytest.mark.parametrize(
    ("state", "evidence"),
    [
        (READY, None),
        ({**READY, "status": "complete"}, DISCARD),
        ({**READY, "prompts": ["win"]}, DISCARD),
        ({**READY, "selfBlocked": True}, DISCARD),
        (READY, {**DISCARD, "context": {"riichi": [True, False, False, False]}}),
        (READY, {**DISCARD, "hand": list(reversed(DRAW))}),
        ({**WAIT, "call_advice": None}, CALL),
        ({**WAIT, "call_advice": {**PASS, "action": "check"}}, CALL),
        (WAIT, {**CALL, "seat": 2}),
        (WAIT, {**CALL, "available": ["pon", "win"]}),
        ({"status": "idle", "hand": [], "candidates": []}, None),
    ],
)
def test_end_or_mismatched_evidence_immediately_cancels_and_passes_through(tab, state, evidence):
    accept(tab, WAIT, CALL)
    accept(tab, state, evidence)
    assert tab.evaluate("requests.length") == 1
    assert tab.evaluate("requests[0].options.signal.aborted")
    reply(tab, {**INFO, "advice": CHI})
    assert last(tab) == state
    assert tab.evaluate("shown.length") == 1


def test_changed_context_or_offer_withdraws_visible_action_and_late_json(tab):
    accept(tab)
    reply(tab)
    accept(tab, READY, {**DISCARD, "context": {"indicators": ["3s"]}})
    assert last(tab)["status"] == "checking" and last(tab)["candidates"] == []
    tab.evaluate("""requests[1].resolve({ok:true,json:()=>new Promise(done=>{window.finish=done})})""")
    accept(tab, WAIT, CALL)
    reply(tab, {**INFO, "advice": CHI}, 2)
    assert last(tab)["call_advice"] == CHI
    tab.evaluate("d => finish(d)", RESULT)
    assert last(tab)["call_advice"] == CHI
    accept(tab, {**WAIT, "prompts": ["pon"]}, {**CALL, "available": ["pon"]})
    assert "call_advice" not in last(tab)
    assert tab.evaluate("requests.length") == 4


def test_new_hand_replaces_a_visible_rule_before_either_model_response(tab):
    accept(tab)
    tab.clock.fast_forward(90)
    assert last(tab)["candidates"] == [RULE]
    new_hand = [*HAND, "N"]
    changed = {**READY, "hand": new_hand, "added": "N", "candidates": [{**RULE, "tile": "N"}]}
    accept(tab, changed, {**DISCARD, "hand": new_hand, "drawn": "N"})
    assert last(tab)["hand"] == new_hand and not last(tab)["candidates"]
    assert "riichi_advice" not in last(tab)
    reply(tab)
    assert last(tab)["status"] == "checking"
    reply(tab, RESULT, 1)
    assert last(tab)["hand"] == new_hand and last(tab)["candidates"] == [PICK]


@pytest.mark.parametrize("discard", ["E", "5mr"])
def test_model_riichi_is_tied_to_its_proposed_discard(tab, discard):
    accept(tab, {**READY, "prompts": ["riichi"]}, {**DISCARD, "available": ["riichi"]})
    reach = {"action": "riichi", "discard": discard, "reason": "可立直"}
    reply(tab, {**RESULT, "riichi_advice": reach})
    result = last(tab)
    if discard == PICK["tile"]:
        assert result["riichi_advice"] == reach and result["candidates"] == [PICK]
    else:
        assert result["inference"]["engine"] == "rules"
        assert result["riichi_advice"] == READY["riichi_advice"]


@pytest.mark.parametrize(
    ("bad", "blocked"),
    [
        ({"index": -1}, []),
        ({"index": 3.5}, []),
        ({"tile": "5m"}, []),
        ({"improvements": None}, []),
        ({}, ["5m"]),
        ({"index": 4, "tile": "5m"}, ["5mr"]),
    ],
)
def test_bad_alternative_or_kuikae_violation_rejects_the_entire_model_result(tab, bad, blocked):
    accept(tab, {**READY, "call_limits": blocked})
    reply(tab, {**RESULT, "candidates": [RULE, {**PICK, **bad}]})
    assert last(tab)["inference"]["engine"] == "rules"
    assert last(tab)["candidates"] == [RULE]
    assert last(tab)["riichi_advice"] == READY["riichi_advice"]


@pytest.mark.parametrize(
    ("advice", "allowed", "valid"),
    [
        (CHI, ["chi"], True),
        (PON, ["pon"], True),
        (PASS, ["pon"], True),
        ({**PASS, "action": "check"}, ["chi"], True),
        (CHI, ["pon"], False),
        ({**PASS, "seat": 2}, ["pon"], False),
        ({**PASS, "offered": "5mr"}, ["pon"], False),
        ({**CHI, "discard": "2m"}, ["chi"], False),
        ({**CHI, "discard": "5mr"}, ["chi"], False),
        ({**CHI, "discard": "4m"}, ["chi"], False),
        ({**CHI, "consumed": ["3m", "7m"]}, ["chi"], False),
        ({**PON, "consumed": ["5mr", "5mr"]}, ["pon"], False),
        ({**PON, "discard": "E"}, ["pon"], False),
    ],
)
def test_call_must_match_offer_buttons_copies_and_kuikae(tab, advice, allowed, valid):
    accept(tab, WAIT, {**CALL, "available": allowed})
    reply(tab, {**INFO, "advice": advice})
    assert last(tab)["call_advice"] == (advice if valid else PASS)
    assert last(tab)["inference"]["engine"] == ("mortal" if valid else "rules")

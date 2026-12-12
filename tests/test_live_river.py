"""Deterministic browser tests for the river/button time join, with no capture."""

from copy import deepcopy

import pytest

pytestmark = pytest.mark.browser
BASE = {"indicators": ["4s"], "rivers": [["E"], ["4m"], ["3m"], ["N"]]}
CHI = ["chi"]
PON = ["pon"]
NEXT = {"seat": 3, "tile": "2p"}


def added(seat=3, tile="2p", source=BASE):
    table = deepcopy(source)
    table["rivers"][seat].append(tile)
    return table


@pytest.fixture(scope="module")
def run(browser, base_url):
    with browser.new_context() as isolated:
        page = isolated.new_page()
        # A same-origin document with no application bootstrap or game session.
        page.goto(base_url + "live-river.js")
        page.evaluate("async () => {window.tracker = (await import(location.href)).createRiverTracker}")

        def timeline(*frames):
            return page.evaluate(
                """frames => {
                    const reader = tracker();
                    return frames.map(frame => {
                        if (frame === null) {reader.reset(); return null;}
                        return reader.observe(...frame);
                    });
                }""",
                frames,
            )

        yield timeline


@pytest.mark.parametrize("seat", [1, 2, 3])
def test_unique_opponent_append_for_pon_and_only_previous_seat_for_chi(run, seat):
    table = added(seat, "5pr")
    offer = {"seat": seat, "tile": "5pr"}
    assert run((BASE, 0), (table, 1200, PON)) == [None, offer]
    assert run((BASE, 0), (table, 400, CHI))[-1] == (offer if seat == 3 else None)
    assert run((BASE, 0), (table, 500, ["pon", "chi"]))[-1] == (offer if seat == 3 else None)


def test_first_read_is_only_a_baseline_and_either_signal_can_arrive_first(run):
    table = added()
    assert run((table, 0, CHI), (table, 100, CHI)) == [None, None]
    assert run((BASE, 0), (BASE, 200, CHI), (table, 1400, CHI)) == [None, None, NEXT]
    assert run((BASE, 0), (table, 200), (table, 720, CHI)) == [None, None, NEXT]
    assert run((BASE, 0), (table, 300), (table, 400)) == [None] * 3


def test_glow_can_hide_a_new_tile_but_never_renews_its_window(run):
    table = added()
    assert run(
        (BASE, 0),
        (table, 200, CHI),
        (table, 500, CHI),
        (BASE, 800, CHI),
        (table, 1150, CHI),
        (table, 2100, CHI),
        (table, 2500, CHI),
        (table, 2600, CHI),
    ) == [None, NEXT, NEXT, None, NEXT, NEXT, None, None]


def test_expired_button_discard_or_baseline_and_reversed_clock_are_never_used(run):
    table = added()
    assert not any(run((BASE, 0, CHI), (BASE, 1200, CHI), (table, 1900, CHI)))
    assert not any(run((BASE, 0), (table, 200), (table, 1200, CHI)))
    assert not any(run((BASE, 0), (table, 3200, CHI)))
    assert not any(run((BASE, 300), (table, 100, CHI)))
    assert not any(run((BASE, 0), None, (table, 200, CHI)))


@pytest.mark.parametrize("buttons", [[], ["win"], ["chi", "win"], ["pon"], ["riichi"]])
def test_disappearing_or_superseded_button_never_revives_the_same_discard(run, buttons):
    table = added()
    assert run((BASE, 0), (table, 100, CHI), (table, 250, buttons), (table, 320, CHI)) == [
        None,
        NEXT,
        None,
        None,
    ]


@pytest.mark.parametrize(
    "changed",
    [
        added(0),
        added(source=added(1)),
        added(source=added()),
        {**added(), "indicators": ["3s"]},
        {**added(), "indicators": []},
        {**added(), "riichi": [True, False, False, False]},
        {**BASE, "rivers": [["E"], [], ["3m"], ["N", "2p"]]},
        {**BASE, "rivers": [["E"], ["9m"], ["3m"], ["N", "2p"]]},
        {**BASE, "rivers": [["E"], ["4m"], ["3m"], ["2p", "N"]]},
        {**BASE, "rivers": [["E"], ["4m"], ["3m"], ["N", None]]},
        {**BASE, "rivers": [["E"], ["4m"], ["3m"]]},
        None,
    ],
)
def test_no_inference_from_ambiguous_actions_or_a_missing_table(run, changed):
    assert not any(run((BASE, 0), (changed, 350, PON), (added(), 520, PON)))


def test_recovery_of_a_preexisting_tail_is_not_a_new_offer(run):
    table = added()
    assert not any(run((table, 0), (BASE, 100, CHI), (table, 240, CHI)))
    assert not any(run((table, 0), (BASE, 120), (table, 230, CHI)))
    assert not any(run((table, 0), (BASE, 120), (BASE, 210), (table, 310, CHI)))


def test_an_unrelated_old_discard_must_not_block_a_fresh_button(run):
    old = added(1, "E")
    current = added(source=old)
    assert run((BASE, 0), (old, 100), (old, 1300), (current, 2500, CHI))[-1] == NEXT


def test_back_to_back_prompts_without_an_idle_frame_do_not_transfer_an_old_offer(run):
    first = added()
    second = added(2, "C", first)
    assert run(
        (BASE, 0),
        (first, 100, CHI),
        (first, 200, CHI),
        (second, 400, PON),
        (second, 500, PON),
        (second, 600),
        (second, 800, PON),
    ) == [None, NEXT, NEXT, None, None, None, None]
    assert run((BASE, 0), (first, 100, PON), (second, 300, PON), (second, 500, PON)) == [
        None,
        NEXT,
        None,
        None,
    ]


def test_physical_positions_distinguish_a_recovered_duplicate_from_an_actual_append(run):
    # Both compressed rows read N,2p,2p. Only the latter advanced one slot.
    old = {**added(), "river_slots": [[0], [0], [0], [0, 2]]}
    for end, expected in (([0, 1, 2], None), ([0, 2, 3], NEXT), ([0, 2, 4], None)):
        new = {**added(source=old), "river_slots": [[0], [0], [0], end]}
        assert run((old, 0), (new, 150, CHI))[-1] == expected
    bad = {**added(), "river_slots": [[0], [0], [0], [0, 0]]}
    assert not any(run((BASE, 0), (bad, 150, CHI)))


def test_a_new_opponent_offer_is_accepted_only_after_the_previous_window_ends(run):
    first = added()
    second = added(1, "F", first)
    assert run((BASE, 0), (first, 180, PON), (second, 380, PON))[-1] is None
    assert run((BASE, 0), (first, 180, PON), (first, 330), (second, 1360, PON))[-1] == {
        "seat": 1,
        "tile": "F",
    }

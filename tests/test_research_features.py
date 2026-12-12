"""Visible-information and action-row invariants for the CPU encoder."""

from copy import deepcopy

import pytest

from quehun.analysis import KINDS, discards, visible_counts
from quehun.coach import Coach
from quehun.game import Game, SeatObservation
from quehun.research.dataset import visible_input

np = pytest.importorskip("numpy")
features = pytest.importorskip("quehun.research.features")
encode = features.encode


def discard(tile, *, called=False, riichi=False):
    return {"tile": tile, "called": called, "riichi": riichi}


def action(kind, tile=None, used=(), slot=None, drawn=False):
    return {"type": kind, "tile": tile, "consumed": list(used), "slot": slot, "tsumogiri": drawn}


def ready():
    hand = "1m 2m 3m 4p 5pr 6p 7m 8m 9m 3s 4s E E N".split()
    return {
        "seat": 2,
        "seat_wind": "W",
        "round_wind": "S",
        "kyoku": 1,
        "honba": 2,
        "kyotaku": 1,
        "remaining": 24,
        "scores": [25000, 24000, 25000, 25000],
        "indicators": ["4p", "4p", "N", "W"],
        "rivers": [
            [discard("P", called=True), discard("5sr")],
            [discard("5p", riichi=True), discard("5s")],
            [discard("5s"), discard("5s"), discard("N", riichi=True)],
            [],
        ],
        "melds": [[], [], [], [{"type": "pon", "tiles": ["P"] * 3}]],
        "riichi": [False, True, True, False],
        "riichi_accepted": [False, True, False, False],
        "declaring": False,
        "last_discard": None,
        "hand": hand,
        "drawn": hand[-1],
        "actions": [action("dahai", t, slot=i, drawn=i == 13) for i, t in enumerate(hand)],
    }


def test_absolute_tiebreak_relative_seats_red_dora_and_called_discard():
    data = ready()
    state, actions = encode(data)
    assert (features.FEATURE_VERSION, features.STATE_SIZE, features.ACTION_SIZE) == (
        "visible-v1",
        640,
        128,
    )
    assert state.shape == (640,) and actions.shape == (14, 128)
    assert state.dtype == actions.dtype == np.float32
    p = state[:578].reshape(17, 34)
    assert p[0, KINDS["5p"]] == 0.25 and p[1, KINDS["N"]] == 1
    assert p[2, KINDS["P"]] == 0.75  # the called white is already in the pon
    assert p[5, KINDS["P"]] == 0.25 and p[12, KINDS["P"]] == 0.75
    assert p[3, KINDS["4p"]] == p[4, KINDS["5p"]] == 0.5
    assert p[4, KINDS["E"]] == p[4, KINDS["N"]] == 0.25
    assert p[13, KINDS["P"]] == 0.5 and p[13, KINDS["5s"]] == 1
    assert np.flatnonzero(state[578:594]).tolist() == [2, 6, 9, 12]
    np.testing.assert_allclose(state[602:609], [0.02, 0, 0, 1 / 3, 0, 1, 2 / 3])
    assert state[609:617].tolist() == [0, 1, 1, 0, 0, 1, 0, 0]
    assert state[620:626].tolist() == [0, 1, 0, 0, 1, 1]
    assert state[637] == 6 / 16
    red = actions[4]
    assert red[KINDS["5p"]] == red[81] == 1
    assert red[94:99].tolist() == [1, 0, 0, 0.5, 0]
    assert red[117:120].tolist() == [3 / 16, 0, 1]
    # N leaves a two-sided wait. The exhausted red/regular 5s is furiten.
    north = actions[13]
    np.testing.assert_allclose(north[113:117], [1 / 9, 1, 4 / 136, 1 / 34])
    assert north[120] == 1


def test_tile_slot_mapping_permutation_and_no_mutation_or_retained_buffers():
    data = ready()
    data["hand"][-1] = data["drawn"] = data["actions"][-1]["tile"] = "E"
    saved = deepcopy(data)
    state, rows = encode(data)
    assert data == saved
    assert rows[11, 79:81].tolist() == [1, 0]  # identical tile in hand
    assert rows[13, 79:81].tolist() == [0, 1]  # drawn physical copy
    assert rows[13, 102] == 1
    data["actions"].reverse()
    state2, rows2 = encode(data)
    np.testing.assert_array_equal(state, state2)
    np.testing.assert_array_equal(rows[::-1], rows2)
    state2.fill(0)
    rows2.fill(0)
    x, y = encode(saved)
    np.testing.assert_array_equal(state, x)
    np.testing.assert_array_equal(rows, y)


def test_three_chi_positions_pon_red_copies_and_both_kuikae_ends():
    data = ready()
    data.update(
        hand="2m 3m 4m 5mr 5m 6m 7m 1p 2p 3p 9m C C".split(),
        drawn=None,
        indicators=["4m"],
        last_discard={"tile": "5m", "seat": 3},
        rivers=[[], [], [], [discard("5m")]],
        melds=[[], [], [], []],
        riichi=[False] * 4,
        riichi_accepted=[False] * 4,
        actions=[
            action("chi", "5m", ["6m", "7m"]),
            action("chi", "5m", ["4m", "6m"]),
            action("chi", "5m", ["3m", "4m"]),
            action("pon", "5m", ["5m", "5mr"]),
            action("none"),
        ],
    )
    state, rows = encode(data)
    assert state[617:620].tolist() == [0, 0, 1]
    assert state[68 + KINDS["5m"]] == 0.75
    np.testing.assert_array_equal(rows[:3, 99:102], np.eye(3))
    # After using 3m + 4m, ban 2m and both fives. The two dragons are one option.
    assert rows[2, 127] == pytest.approx(7 / 14)
    assert rows[3, 34 + KINDS["5m"]] == 0.5 and rows[3, 82] == 1
    assert rows[3, 117] == 4 / 16  # two hand fives plus red bonus plus claimed dora
    assert rows[4, 117] == 3 / 16 and rows[4, 127] == 0


def test_nine_terminals_and_win_are_terminal_actions_without_a_future_projection():
    data = ready()
    hand = "1m 9m 1p 9p 1s 9s E S W N P F C C".split()
    data.update(
        hand=hand,
        drawn="C",
        seat=0,
        seat_wind="E",
        round_wind="E",
        scores=[25000] * 4,
        honba=0,
        kyotaku=0,
        remaining=69,
        indicators=["4p"],
        rivers=[[], [], [], []],
        melds=[[], [], [], []],
        riichi=[False] * 4,
        riichi_accepted=[False] * 4,
        actions=[action("dahai", t, slot=i, drawn=i == 13) for i, t in enumerate(hand)]
        + [action("ryukyoku"), action("tsumo", "C")],
    )
    state, rows = encode(data)
    assert state[639] == 0  # complete thirteen orphans
    assert rows[-2, 78] == rows[-1, 111] == 1 and rows[-2, 111] == 0
    assert not rows[-2:, 112:].any()
    assert rows[13, 114] == 1
    assert round(rows[13, 116] * 34) == 13


def test_reach_uses_only_tenpai_discards_and_preserves_declaration_stage():
    data = ready()
    data["actions"].append(action("reach"))
    _, rows = encode(data)
    reach = rows[-1]
    assert reach[114] == 1 and reach[127] == pytest.approx(1 / 14)
    np.testing.assert_array_equal(reach[113:121], rows[13, 113:121])
    data["hand"][-1] = data["drawn"] = data["actions"][13]["tile"] = "E"
    data["riichi"][0] = data["declaring"] = True
    data["actions"] = [data["actions"][i] for i in (9, 10, 11, 12, 13)]
    # Each offered slot is preserved, including the three copies of E.
    state, rows = encode(data)
    assert state[597] == state[609] == 1 and state[613] == 0
    np.testing.assert_allclose(rows[:, 102] * 14, [10, 11, 12, 13, 14])


def test_changing_invisible_deal_cannot_change_the_visible_vectors():
    obs = Game(0, lambda _: 0).obs
    source = visible_input(obs)
    altered = deepcopy(obs.events)
    opening = next(e for e in altered if e["type"] == "start_kyoku")
    opening["tehais"][1] = "1p 2p 3p 4p 5p 6p 1s 3s 6s 7s 8s S S".split()
    masked = visible_input(SeatObservation(obs, altered))
    assert source == masked
    for original, blind in zip(encode(source), encode(masked), strict=True):
        np.testing.assert_array_equal(original, blind)


@pytest.mark.parametrize("key", ["wall", "seed", "label", "result", "next_draw", "opponent_hands"])
def test_reject_injected_future_or_private_information(key):
    data = ready()
    with pytest.raises(ValueError):
        encode({**data, key: "7m"})
    data["actions"][0][key] = 1
    with pytest.raises(ValueError):
        encode(data)


def test_invalid_physical_state_and_bad_slot_fail_before_encoding():
    data = ready()
    data["indicators"].append("5pr")
    with pytest.raises(ValueError):
        encode(data)
    data = ready()
    data["actions"][0]["slot"] = 1
    with pytest.raises(ValueError):
        encode(data)
    with pytest.raises(ValueError):
        encode({"input": ready(), "label": {"action": 0}})


def test_complete_local_match_matches_independent_visible_counts_and_discard_metrics():
    coach = Coach("rules")
    seen = set()

    def choose(obs):
        data = visible_input(obs)
        state, rows = encode(data)
        assert state.shape == (640,) and rows.shape == (len(obs.legal_actions()), 128)
        assert np.isfinite(state).all() and np.isfinite(rows).all()
        assert max(abs(state).max(), abs(rows).max()) <= 1
        counts = visible_counts(obs)
        np.testing.assert_array_equal(state[68:102] * 4, [counts[i] for i in range(34)])
        facts = discards(obs, obs.legal_actions())
        for i, action in enumerate(data["actions"]):
            kind = action["type"]
            seen.add(kind)
            assert rows[i, 68 + features.ACTION_TYPES.index(kind)] == 1
            if i in facts:
                assert round(rows[i, 113] * 9) - 1 == facts[i].shanten
                assert round(rows[i, 115] * 136) == facts[i].ukeire
            if kind in {"ankan", "kakan"}:
                assert rows[i, 117] == state[637]
        return coach.choose(obs)

    game = Game(0, choose)
    while game.phase != "game_end":
        if game.phase == "round_end":
            game.next_round()
        else:
            game.play(choose(game.obs))
    assert seen == set(features.ACTION_TYPES) - {"ryukyoku"}

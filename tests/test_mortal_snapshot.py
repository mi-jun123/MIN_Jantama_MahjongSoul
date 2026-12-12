"""Cross-check the snapshot format against native MJAI events and local ONNX."""

import json
import math
import sys

import pytest
from riichienv import check_riichi_candidates

from quehun.context import TableContext
from quehun.game import Game, tile
from quehun.hand import _inventory
from quehun.mortal import ModelError, MortalPolicy
from quehun.mortal.artifacts import POLICY, model_dir
from quehun.mortal.snapshot import _encode_snapshot, rank_snapshot

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.model

HAND = "1m 2m 3m 5m 5mr 6m 7m 5p 6p 7p 1s 1s 8s".split()
DRAWN = [*HAND, "9s"]
TABLE = TableContext(
    indicators=["9p"], scores=[25000] * 4, kyoku=1, remaining=69, seat_wind="E", round_wind="E"
)
DISCARDS = [0, 1, 2, 4, 5, 6, 13, 14, 15, 18, 25, 26, 34, 37]


@pytest.fixture(scope="module")
def policy():
    if not (model_dir() / POLICY.filename).is_file():
        pytest.skip("Optional verified weights are not installed")
    return MortalPolicy()


def _deal(hand):
    return dict(
        type="start_kyoku",
        bakaze="E",
        kyoku=1,
        honba=0,
        kyotaku=0,
        oya=0,
        scores=[25000] * 4,
        dora_marker="9p",
        tehais=[hand] + [["?"] * 13] * 3,
    )


def _compare(events, hand, context, **decision):
    state = pytest.importorskip("mjai.mlibriichi.state").PlayerState(0)
    for event in events:
        state.update(json.dumps(event))
    reference, mask = state.encode_obs(3, False)
    snapshot = _encode_snapshot(hand, context, np.flatnonzero(mask).tolist(), **decision)
    features, legal = snapshot.encode_obs(3, False)
    assert features.shape == (934, 34) and features.dtype == np.float32
    assert legal.shape == (46,) and legal.dtype == bool
    np.testing.assert_array_equal(legal, mask)
    # Honba and deposits are not read from a screenshot. Neither are the
    # opponents' melds, so the visible dora count per opponent is unknown.
    reference[55:59] = 0
    reference[755:764] = 0
    np.testing.assert_allclose(features, reference, atol=1e-6)
    return features


@pytest.mark.parametrize("seed", [1, 2, 54, 184, 2387])
def test_initial_discard_matches_native_on_visible_planes(seed):
    obs = Game(seed=seed, choose=lambda _: 0).obs
    table = TABLE.model_copy(update={"indicators": list(map(tile, obs.dora_indicators))})
    _compare(obs.events[1:], list(map(tile, obs.hand)), table, drawn=tile(obs.drawn_tile))


@pytest.mark.parametrize("declared", [False, True])
def test_native_before_and_after_declaration(declared):
    events = [_deal(HAND), dict(type="tsumo", actor=0, pai="9s")]
    if declared:
        events.append(dict(type="reach", actor=0))
    x = _compare(events, DRAWN, TABLE, drawn="9s", declared=declared)
    assert x[923].all() == declared
    assert x[924].all() != declared
    assert np.flatnonzero(x[921]).tolist() == [4]


def test_pending_declaration_restricts_discards_even_before_riichi_is_accepted(policy):
    # A restricted follow-up decision observed in the local seed 2 hanchan.
    hand = "3m 5m 4p 6p 6p 6p 7p 8p 9p 4s 6s 7s 8s 4m".split()
    ids, _ = _inventory(hand, [])
    legal = {t // 4 for t in check_riichi_candidates(ids)}
    assert legal == {12, 21}
    ranked = rank_snapshot(policy, hand, TABLE, sorted(legal), drawn="4m", declared=True)
    assert {i for i, _ in ranked} == legal
    with pytest.raises(ModelError):
        rank_snapshot(policy, hand, TABLE, [3, 12, 21], drawn="4m", declared=True)


def test_partial_ron_yaku_and_exhausted_wait_match_native():
    for hand in (
        "8p E 3p 2m E 8p 6s 3m 9p 4p 5p 8s 7s 1m".split(),
        "1s 6m 8m 7m 8p 6m 9p 8p 9p 7p 9m 6m 9p 7p".split(),
    ):
        events = [_deal(hand[:-1]), dict(type="tsumo", actor=0, pai=hand[-1])]
        _compare(events, hand, TABLE, drawn=hand[-1])


def test_native_call_window_counts_offer_once():
    events = [
        _deal(HAND),
        dict(type="tsumo", actor=3, pai="?"),
        dict(type="dahai", actor=3, pai="5m", tsumogiri=True),
    ]
    x = _compare(events, HAND, TABLE, offered="5m", seat=3)
    assert x[880, 4] == 0.75
    assert x[916, 4] and x[925].all() and x[928].all()


@pytest.mark.parametrize("seat", [1, 2, 3])
def test_red_offer_and_three_chi_positions_match_native(seat):
    hand = "3m 4m 5m 5m 6m 7m 1p 3p 6p 9s 4s 2s E".split()
    events = [
        _deal(hand),
        dict(type="tsumo", actor=seat, pai="?"),
        dict(type="dahai", actor=seat, pai="5mr", tsumogiri=True),
    ]
    x = _compare(events, hand, TABLE, offered="5mr", seat=seat)
    assert x[917].all() and x[928].all()
    assert x[925:928].all() == (seat == 3)


def test_four_visible_rivers_and_unequal_scores_match_native():
    table = TABLE.model_copy(
        update=dict(
            remaining=65, rivers=[["P"], ["7s"], ["4m"], ["F"]], scores=[5800, 11000, 7600, 75600]
        )
    )
    events = [_deal(HAND) | {"scores": table.scores}]
    for seat, (name,) in enumerate(table.rivers):
        events.append(dict(type="tsumo", actor=seat, pai="?" if seat else name))
        events.append(dict(type="dahai", actor=seat, pai=name, tsumogiri=True))
    events.append(dict(type="tsumo", actor=0, pai="9s"))
    _compare(events, DRAWN, table, drawn="9s")


def test_missing_information_and_tied_ranks_are_not_assumed():
    state = _encode_snapshot(DRAWN, TableContext(), [0, 4, 34])
    x = state.features
    for part in (x[7:69], x[69:751], x[751:880], x[881:916], x[920:934]):
        assert not part.any()
    assert x[880, 4] == 0.5 and x[4].all()
    with pytest.raises(ModelError):
        state.encode_obs(3, True)
    table = TableContext(scores=[25000] * 4)
    assert not _encode_snapshot(DRAWN, table, [4]).features[47:51].any()


def test_relative_scores_tiebreak_winds_and_opponent_riichi():
    table = TableContext(
        scores=[24000, 28000, 24000, 24000],
        seat_wind="S",
        round_wind="S",
        kyoku=3,
        remaining=21,
        riichi=[False, True, False, True],
    )
    x = _encode_snapshot(DRAWN, table, [4], drawn="9s").features
    np.testing.assert_allclose(x[7:47:10, 0], [0.24, 0.28, 0.24, 0.24])
    assert x[50].all() and x[53].all()
    assert x[59, 28] and x[60, 28] and x[61, 0] == pytest.approx(6 / 7)
    assert x[751, 0] == pytest.approx(21 / 69)
    assert x[899:905, 0].tolist() == [1, 0, 1, 1, 0, 1]
    assert not x[881:899].any()


def test_preserve_slot_gaps_and_explicit_final_offer_position():
    table = TableContext(
        indicators=["4m"],
        rivers=[["5pr", "9m"], [], [], ["3s"]],
        river_slots=[[0, 2], [], [], [1]],
    ).model_copy(update={"river_slots": [[0, 2], [], [], [1, 5]]})
    x = _encode_snapshot(HAND, table, [38, 41, 45], offered="5m", seat=3).features
    assert x[70, 13] and x[71].all() and not x[74].any() and x[78, 8]
    assert x[94, 8] and not x[98].any() and x[102, 13]
    assert x[165, 13] == pytest.approx(math.exp(-1))
    assert x[559 + 8 * 5, 4] and x[607, 4] and x[607 + 8 * 4, 20]
    assert x[918].all() and x[880, 4] == 0.75 and x[752, 0] == 0.25
    assert table.rivers[3] == ["3s"] and table.river_slots[3] == [1, 5]


def test_closed_waits_and_discard_furiten():
    hand = "1m 1m 1m 2m 3m 4m 5m 6m 7m 8m 9m N N".split()
    table = TABLE.model_copy(update={"rivers": [["4m"], [], [], []]})
    x = _encode_snapshot(hand + ["9p"], table, [17], drawn="9p").features
    assert np.flatnonzero(x[905]).tolist() == [0, 3, 6, 30]
    assert x[906].all() and x[907].all() and not x[922].any()


def test_order_of_visible_melds_and_red_five():
    table = TableContext(melds=["N", "N", "N", "3m", "5mr", "4m"])
    hand = "1p 2p 3p 2s 3s 4s 8s 9s".split()
    x = _encode_snapshot(hand, table, [25, 26], drawn="9s").features
    assert np.flatnonzero(x[796]).tolist() == [2, 3, 4]
    assert x[800].all() and x[801:804, 30].all()
    assert x[880, 30] == 0.75 and not x[4].any()


def test_just_called_hand_matches_native_shape_without_reinserting_claimed_tile(policy):
    hand = HAND[:3] + HAND[5:]
    table = TABLE.model_copy(update={"melds": ["5mr", "5m", "5m"]})
    state = pytest.importorskip("mjai.mlibriichi.state").PlayerState(0)
    events = [
        _deal(HAND),
        dict(type="tsumo", actor=3, pai="?"),
        dict(type="dahai", actor=3, pai="5m", tsumogiri=True),
        dict(type="pon", actor=0, target=3, pai="5m", consumed=["5m", "5mr"]),
    ]
    for event in events:
        state.update(json.dumps(event))
    reference, mask = state.encode_obs(3, False)
    indices = np.flatnonzero(mask).tolist()
    x = _encode_snapshot(hand, table, indices, after_call=True).features
    np.testing.assert_array_equal(x[905:], reference[905:])
    np.testing.assert_array_equal(x[796:881], reference[796:881])
    assert x[880, 4] == 0.75 and not x[789].any()
    assert rank_snapshot(policy, hand, table, indices, after_call=True)[0][0] == 25


@pytest.mark.parametrize(
    "indices,kwargs,expected",
    [
        (DISCARDS, {"drawn": "9s"}, 37),
        ([4, 34], {"drawn": "9s", "declared": True}, 4),
        ([38, 41, 45], {"offered": "5m", "seat": 3}, 45),
    ],
)
def test_real_cpu_forward(policy, indices, kwargs, expected):
    hand = HAND if "offered" in kwargs else DRAWN
    ranked = rank_snapshot(policy, hand, TABLE, indices, **kwargs)
    assert ranked[0][0] == expected
    assert sorted(code for code, _ in ranked) == sorted(indices)
    assert all(math.isfinite(q) for _, q in ranked)
    assert ranked == sorted(ranked, key=lambda item: -item[1])


@pytest.mark.parametrize(
    "hand,indices,kwargs,update",
    [
        (DRAWN, [], {}, {}),
        (DRAWN, [4, 4], {}, {}),
        (DRAWN, [True], {}, {}),
        (DRAWN, [35], {}, {}),
        (DRAWN, [42], {}, {}),
        (DRAWN, [45], {}, {}),
        (DRAWN, [0], {"drawn": "8p"}, {}),
        (DRAWN, [0], {"declared": True}, {}),
        (DRAWN, [0], {"after_call": True}, {}),
        (DRAWN[:11], [0], {"after_call": True, "drawn": "1m"}, {"melds": ["N", "N", "N"]}),
        (HAND, [41, 45], {"after_call": True, "seat": 3, "offered": "5m"}, {}),
        (DRAWN, [37], {}, {"remaining": 3}),
        (DRAWN, [37], {}, {"scores": [900, 24000, 29000, 46100]}),
        (DRAWN, [0], {}, {"riichi": [True, False, False, False]}),
        (HAND, [38, 45], {"offered": "5m", "seat": 1}, {}),
        (HAND, [41, 45], {"offered": "5m", "seat": 0}, {}),
        (HAND, [41, 45], {"offered": "5mr", "seat": 1}, {}),
        (HAND, [41, 45], {"offered": "5m", "seat": 1}, {"river_slots": [[0], [], [], []]}),
        (DRAWN[:11], [0], {}, {}),
        (DRAWN[:11], [0], {}, {"melds": ["N", "N", "E"]}),
    ],
)
def test_refuse_unsupported_or_conflicting_snapshots(hand, indices, kwargs, update):
    class NoInference:
        def _evaluate(self, *_):
            pytest.fail("Invalid snapshots must be rejected before inference")

    with pytest.raises(ModelError):
        rank_snapshot(NoInference(), hand, TABLE.model_copy(update=update), indices, **kwargs)


def test_no_numpy_dependency_for_module_import_and_clean_failure(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    with pytest.raises(ModelError) as failure:
        rank_snapshot(None, DRAWN, TABLE, [4])
    assert isinstance(failure.value.__cause__, ImportError)

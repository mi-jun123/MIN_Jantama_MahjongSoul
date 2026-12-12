"""Kuikae on the immediate post-call decision, using only concealed tiles."""

import random
from time import perf_counter

import pytest
from riichienv import ActionType as T
from riichienv import GameRule, RiichiEnv

from quehun.game import tile
from quehun.hand import analyze_hand
from quehun.live import Hand, evaluate
from quehun.live import hand as manual
from quehun.vision import Reading


@pytest.mark.parametrize(
    ("spent", "blocked"),
    [
        ("1m 2m", ["3m"]),
        ("8s 9s", ["7s"]),
        ("4p 6p", ["5p"]),
        ("5sr 6s", ["4s", "7s"]),
        ("2p 3p", ["1p", "4p"]),
        ("5pr 5p", ["5p"]),
        ("C C", ["C"]),
    ],
)
def test_red_aware_differences_and_canonical_call_limits(spent, blocked):
    tiles = "5p 1m 3s C 7s".split()
    previous = [*reversed(tiles), *spent.split()]
    result = manual(Hand(hand=tiles, previous=previous))
    assert result["status"] == "ready"
    assert result["call_limits"] == blocked
    assert "食替禁打" in result["note"]
    assert all(c["tile"][:2] not in blocked for c in result["candidates"])


def test_filter_before_top_three_and_never_recommend_an_illegal_red_copy():
    current = "1m 3m 6m 8m 9m 3p 6p 6s 8s F F".split()
    first = analyze_hand(current)
    assert [c["tile"] for c in first["candidates"]] == ["3p", "6p", "9m"]
    assert "未核对食替" in first["note"]
    called = analyze_hand(current, previous=[*current, "4p", "5p"])
    choices = [c["tile"] for c in called["candidates"]]
    assert choices[0] == "9m" and len(choices) == 3
    assert not {"3p", "6p"}.intersection(choices)
    red = ["5pr", "5p", "1m", "3s", "C"]
    result = analyze_hand(red, previous=[*red, "4p", "6p"])
    assert all(c["tile"] not in ("5p", "5pr") for c in result["candidates"])


@pytest.mark.parametrize("count", [11, 8, 5, 2])
def test_known_pon_deducts_all_three_copies_and_normal_draw_clears_limits(count):
    current = "E 8s 1m 2m 3m 4p 5p 6p 6s 7s 8s".split()[:count]
    before = [*current, "E", "E"]
    result = analyze_hand(current, previous=before)
    assert result["call_limits"] == ["E"]
    assert all(c["tile"] != "E" for c in result["candidates"])
    assert all(i["tile"] != "E" for c in result["candidates"] for i in c["improvements"])
    normal = analyze_hand(current)
    assert normal["call_limits"] == []


def test_unknown_two_sided_tile_does_not_reduce_either_possible_wait():
    current = "3p 6p".split()
    result = analyze_hand(current, previous=[*current, "4p", "5p"])
    assert result["status"] == "checking"
    assert result["call_limits"] == ["3p", "6p"]
    assert not result["candidates"]
    shape = "3p 6p 4s 4s N".split()
    result = analyze_hand(shape, previous=[*shape, "4p", "5p"])
    reference = analyze_hand(shape, visible=["4p", "5p"])
    ref = next(c for c in reference["candidates"] if c["tile"] == "N")
    first = next(c for c in result["candidates"] if c["tile"] == "N")
    assert first["improvements"] == ref["improvements"]


@pytest.mark.parametrize("prior", ["1m 3m", "1m 2m 3m 4m", "E P 1m 3s", "E P E ?", "E P 5mr 5mr"])
def test_untrusted_history_is_not_forced_into_a_call(prior):
    result = analyze_hand(["E", "P"], previous=prior.split())
    assert result["status"] == "ready"
    assert result["call_limits"] == []
    assert "前后手牌不符" in result["note"]
    assert result["candidates"] == analyze_hand(["E", "P"])["candidates"]


@pytest.mark.parametrize("size", [1, 4, 7, 10, 13])
def test_only_physically_valid_waiting_hands_can_be_used_as_baselines(size):
    tiles = [tile(i) for i in range(size)]
    assert evaluate(Reading(tiles), perf_counter())["status"] == "waiting"
    invalid = ["?"] if size == 1 else ["5pr", "5pr", *tiles[2:]]
    assert evaluate(Reading(invalid), perf_counter())["status"] == "checking"
    if size >= 7:
        assert evaluate(Reading(["E"] * size), perf_counter())["status"] == "checking"


@pytest.mark.parametrize("seed", [5, 46, 100, 157])
def test_real_engine_post_call_choices_match_kuikae(seed):
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_mjsoul(), validate_actions=True)
    observations = env.reset(seed=seed)
    rng = random.Random(seed)
    blocked_cases = complete_shapes = 0
    for _ in range(150):
        if env.done() or not observations:
            break
        moves = {}
        for seat, obs in sorted(observations.items()):
            actions = sorted(
                obs.legal_actions(), key=lambda a: (int(a.action_type), a.tile or 0, a.consume_tiles)
            )
            last = obs.events[-1]
            if last["type"] in ("chi", "pon") and last["actor"] == seat:
                current = [tile(t) for t in sorted(obs.hand)]
                legal = {tile(a.tile) for a in actions if a.action_type == T.DISCARD}
                result = analyze_hand(current, previous=[*current, *last["consumed"]])
                assert result["status"] == "ready"
                assert {t for t in current if t[:2] not in result["call_limits"]} == legal
                assert all(c["tile"] in legal for c in result["candidates"])
                blocked_cases += bool(set(current) - legal)
                complete_shapes += analyze_hand(current)["status"] == "complete"
            calls = [a for a in actions if a.action_type in (T.CHI, T.PON)]
            discards = [a for a in actions if a.action_type == T.DISCARD]
            moves[seat] = rng.choice(calls or discards or actions)
        observations = env.step(moves)
    if seed in (5, 46):
        assert blocked_cases
    else:
        assert complete_shapes  # Chi/pon can leave a pair, but the discard remains compulsory.

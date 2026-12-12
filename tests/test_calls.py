"""Pre-call advice uses only the offered tile and the acting seat's view."""

from random import Random

import pytest
from riichienv import ActionType as T
from riichienv import GameRule, RiichiEnv

from quehun.calls import _options, advise_call
from quehun.context import TableContext
from quehun.game import tile

DRAGON = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p C C 9m".split()
SIMPLE = "2m 3m 4m 2p 3p 4p 2s 3s 4p 4p 3m 4m E".split()
RED = "2m 3m 4m 2p 3p 4p 6s 7s 4s 4s 5mr 5m 9m".split()


@pytest.mark.parametrize("seat", [1, 2, 3])
def test_dragon_pon_compares_pass_with_call_and_counts_offered_once(seat):
    table = TableContext(rivers=[[], ["5sr", "8s"], [], []])
    result = advise_call(DRAGON, "C", seat, table)
    assert result["action"] == "pon" and result["consumed"] == ["C", "C"]
    assert (result["seat"], result["offered"], result["discard"]) == (seat, "C", "9m")
    assert (result["pass_shanten"], result["pass_ukeire"]) == (1, 9)
    assert (result["shanten"], result["ukeire"]) == (0, 6)
    assert "役牌" in result["reason"]


def test_chi_is_only_from_previous_and_tanyao_does_not_count_terminal_waits():
    for seat in (1, 2):
        assert advise_call(SIMPLE, "5mr", seat) is None
    assert advise_call(SIMPLE, "5mr", 3, available={"pon"}) is None
    assert advise_call(SIMPLE, "5mr", 3, available=set()) is None
    result = advise_call(SIMPLE, "5mr", 3, available={"chi"})
    assert (result["action"], result["consumed"], result["discard"]) == ("chi", ["3m", "4m"], "E")
    assert result["ukeire"] == 4  # Only 4s secures tanyao. A 1s also completes the shape.
    assert "断幺" in result["reason"]


def test_red_choice_action_mask_and_impossible_copy_are_distinct():
    result = advise_call(RED, "5m", 3, available={"chi", "pon"})
    assert result["action"] == "pon" and result["consumed"] == ["5mr", "5m"]
    assert advise_call(RED, "5m", 3, available={"chi"})["action"] == "pass"
    assert advise_call(RED, "5mr", 3)["action"] == "check"
    assert advise_call(RED, "5m", 1, TableContext(indicators=["5mr"]))["action"] == "check"


def test_dora_and_uncertain_winds_do_not_count_as_open_yaku():
    hand = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p 3m 4m 9m".split()
    result = advise_call(hand, "5mr", 3, TableContext(indicators=["4m"]))
    assert result["action"] == "pass" and "役" in result["reason"]
    winds = ["E" if t == "C" else t for t in DRAGON]
    assert advise_call(winds, "E", 1)["action"] == "pass"
    flush = "1m 2m 3m 4m 5m 6m 6m 7m 9m 9m E E 9p".split()
    assert "染手" in advise_call(flush, "E", 1)["reason"]


def test_ron_check_precedes_action_masks_and_riichi_lock():
    ron = "1m 2m 3m 1p 2p 3p 6s 7s 8s 4p 4p C C".split()
    locked = TableContext(riichi=[True, False, False, False])
    for table in (None, locked):
        for mask in (None, {"pon"}, set()):
            result = advise_call(ron, "C", 1, table, available=mask)
            assert result["action"] == "check" and "荣和" in result["reason"]
            assert result["discard"] is None and result["consumed"] == []
    assert advise_call(DRAGON, "C", 1, locked) is None
    assert advise_call(DRAGON, "N", 1) is None
    tenpai = DRAGON[:-1] + ["C"]
    assert advise_call(tenpai, "3m", 3)["action"] == "pass"


def test_avoid_furiten_and_require_genbutsu_against_every_riichi():
    own = TableContext(rivers=[["5s"], [], [], []])
    assert advise_call(DRAGON, "C", 1, own)["action"] == "pass"
    table = TableContext(riichi=[False, True, False, True], rivers=[[], ["9m"], [], []])
    assert advise_call(DRAGON, "C", 1, table)["action"] == "pass"
    table.rivers[3].append("9m")
    result = advise_call(DRAGON, "C", 1, table)
    assert result["action"] == "pon" and result["discard"] == "9m"


def test_prior_sets_must_be_complete_and_current_call_respects_kuikae():
    hand = "1m 4m 1p 6s 8p 8s 7s 3p 4p 5p".split()
    for melds in ([], ["C", "C"], ["C", "E", "P"], ["C"] * 3 + ["E"] * 3):
        assert advise_call(hand, "6p", 3, TableContext(melds=melds))["action"] == "check"
    result = advise_call(hand, "6p", 3, TableContext(melds=["C"] * 3))
    assert result["action"] == "chi" and result["consumed"] == ["4p", "5p"]
    assert result["discard"] == "1m"  # The remaining 3p is forbidden.
    for size in (7, 4):
        partial = TableContext(melds=["F"] * 3)
        assert advise_call(DRAGON[-size:], "C", 1, partial)["action"] == "check"
    three_sets = TableContext(melds="2m 3m 4m 1p 1p 1p 5sr 5s 5s 5s".split())
    assert advise_call(["C", "C", "E", "N"], "C", 2, three_sets)["action"] == "pon"


def test_invalid_inputs_rejected():
    for seat in (True, 0, 4, "1"):
        with pytest.raises(ValueError):
            advise_call(DRAGON, "C", seat)
    with pytest.raises(ValueError):
        advise_call(DRAGON, "?", 1)
    with pytest.raises(ValueError):
        advise_call(DRAGON, "C", 2, available={"kan"})


def _verify_sample(seed):
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_mjsoul(), validate_actions=True)
    observations = env.reset(seed=seed)
    rng = Random(seed)
    verified = set()
    for _ in range(145):
        if not observations or env.done():
            break
        choices = {}
        for seat, obs in sorted(observations.items()):
            moves = sorted(
                obs.legal_actions(), key=lambda a: (int(a.action_type), a.tile or 0, a.consume_tiles)
            )
            discards = [a for a in moves if a.action_type == T.DISCARD]
            calls = [a for a in moves if a.action_type in (T.CHI, T.PON)]
            choices[seat] = rng.choice(calls or discards or moves)
            if not calls:
                continue
            last = obs.events[-1]
            prior = {m.called_tile for groups in obs.melds for m in groups if m.opened}
            prior.add(calls[0].tile)  # The current discard is supplied separately.
            table = TableContext(
                indicators=[tile(t) for t in obs.dora_indicators],
                riichi=[obs.riichi_declared[(seat + i) % 4] for i in range(4)],
                rivers=[
                    [tile(t) for t in obs.discards[(seat + i) % 4] if t not in prior] for i in range(4)
                ],
                melds=[tile(t) for m in obs.melds[seat] for t in m.tiles],
            )
            legal = {
                (
                    "chi" if a.action_type == T.CHI else "pon",
                    tuple(sorted(tile(t) for t in a.consume_tiles)),
                ): a
                for a in calls
            }
            hand = [tile(t) for t in obs.hand]
            offered, origin = last["pai"], (last["actor"] - seat) % 4
            assert set(legal) == {
                (action, tuple(sorted([hand[i], hand[j]])))
                for action, i, j in _options(hand, offered, origin, {"chi", "pon"})
            }, seed
            result = advise_call(hand, offered, origin, table, available={kind for kind, _ in legal})
            assert result
            if result["action"] in ("chi", "pon"):
                choices[seat] = legal[result["action"], tuple(sorted(result["consumed"]))]
                # Resolve each recommendation separately after it was made.
                # A competing claim in the sample could preempt this call.
                branch = {
                    other: next(a for a in state.legal_actions() if a.action_type == T.PASS)
                    for other, state in observations.items()
                    if other != seat
                }
                branch[seat] = choices[seat]
                following = env.clone().step(branch)[seat]
                assert result["discard"] in {
                    tile(a.tile) for a in following.legal_actions() if a.action_type == T.DISCARD
                }, (seed, seat, result)
                verified.add(result["action"])
                if any(t.endswith("r") for t in result["consumed"]):
                    verified.add("red")
        observations = env.step(choices)
    return verified


def test_actual_engine_call_and_following_discard_are_both_legal():
    assert _verify_sample(0) == {"chi", "pon", "red"}


@pytest.mark.slow
def test_more_engine_call_windows():
    verified = set()
    for seed in range(1, 150):
        verified.update(_verify_sample(seed))
    assert verified == {"chi", "pon", "red"}

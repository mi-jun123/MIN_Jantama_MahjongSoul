from types import SimpleNamespace

import pytest
from riichienv import Action, ActionType, Meld, MeldType, parse_hand

from quehun.analysis import discards, dora_kind, visible_counts, yakuman_hint
from quehun.coach import Coach
from quehun.game import Game


def seat(hand):
    return SimpleNamespace(
        player_id=0,
        hand=parse_hand(hand)[0],
        discards=[[], [], [], []],
        dora_indicators=[],
        melds=[[], [], [], []],
        riichi_declared=[False] * 4,
        events=[],
    )


def test_riichi_passed_normal_five_also_covers_red_only_for_that_player():
    obs = seat("123406m123s123p11z")
    obs.riichi_declared = [False, True, False, True]
    obs.discards[2] = [17]
    obs.events = [
        {"type": "reach_accepted", "actor": 3},
        {"type": "dahai", "actor": 2, "pai": "5m"},
        {"type": "reach_accepted", "actor": 1},
    ]
    actions = [Action(ActionType.DISCARD, tile=16)]
    result = discards(obs, actions)[0]
    assert result.safe_count == 1 and result.riichi_count == 2
    assert result.risk == "对1/2家立直为现物"
    obs.events.pop(0)  # A partial observation must not infer safety before a known declaration.
    assert discards(obs, actions)[0].safe_count == 0


def test_unseen_counts_called_discard_once_and_dead_wait():
    obs = seat("123m123p123s456s17z")
    # After discarding red dragon only east completes this hand.
    obs.discards[1] = [109]
    obs.melds[2].append(Meld(MeldType.Pon, [109, 110, 111], True, 1))
    assert visible_counts(obs)[27] == 4
    action = Action(ActionType.DISCARD, tile=132)
    metrics = discards(obs, [action])[0]
    assert (metrics.shanten, metrics.ukeire) == (0, 0)
    obs.melds[2].clear()
    assert discards(obs, [action])[0].ukeire == 2


def test_furiten_wait_keeps_exhausted_winning_kinds():
    from quehun.coach import _discard_reason

    obs = seat("123m123p123s45s11z7z")
    obs.round_wind = 0
    obs.discards[0] = [82]
    # 3s already in hand, the other three visible. 6s is live, but 3s
    # was discarded by us, so our entire 3s/6s wait is furiten.
    obs.discards[1] = [81, 83]
    action = Action(ActionType.DISCARD, tile=132)
    m = discards(obs, [action])
    assert m[0].shanten == 0
    assert m[0].ukeire == 4
    explanation = _discard_reason(action, m[0], obs, m)
    assert "六索" in explanation and "振听" in explanation


def test_physical_call_duplicates_retained_only_for_red():
    coach = Coach("rules")
    obs = seat("4405m123p123s115z")
    obs.oya = obs.round_wind = 0
    obs.legal_actions = lambda: [
        Action(ActionType.CHI, 8, [12, 17]),
        Action(ActionType.CHI, 8, [13, 17]),
        Action(ActionType.CHI, 8, [12, 16]),
        Action(ActionType.PASS),
    ]
    assert [c["index"] for c in coach.advise(obs)["candidates"]] == [3, 0, 2]


@pytest.mark.parametrize(("indicator", "kind"), [(32, 0), (16, 5), (120, 27), (132, 31)])
def test_dora_cycle(indicator, kind):
    assert dora_kind(indicator) == kind


def test_yakuman_filter():
    obs = seat("119m19p19s123456z2m")
    assert "国士无双" in yakuman_hint(obs)
    obs.discards[1] = [132, 133, 134, 135]
    assert yakuman_hint(obs) is None
    dragons = seat("55566677z123m123s")
    assert "大三元" in yakuman_hint(dragons)
    dragons.discards[2] = [134, 135]
    assert yakuman_hint(dragons) is None
    assert "双碰" in yakuman_hint(seat("111222m33344p55s9m"))
    assert "单骑" in yakuman_hint(seat("111222m333444p56s"))


@pytest.mark.parametrize(
    "ranked",
    [[], [(999, 2.0)], [(0, float("nan"))], [(1, 1.0), (1, 0.0)], [(0, 1.0)]],
)
def test_invalid_inference_falls_back(ranked):
    coach = Coach("rules")
    obs = Game(11, coach.choose).obs
    expected = coach.choose(obs)
    coach.model = SimpleNamespace(rank=lambda _: ranked)
    advice = coach.advise(obs)
    assert advice["index"] == expected
    assert advice["source"] == "规则策略"
    assert coach.notice and coach.fallbacks == 1
    assert advice["tenpai"] is None


def test_bad_tenpai_does_not_suppress_legal_recommendation():
    coach = Coach("rules")
    obs = Game(11, coach.choose).obs
    coach.model = SimpleNamespace(
        rank=lambda o: [(i, 1.0) for i in range(len(o.legal_actions()))],
        tenpai=lambda _: {"tenpai": [0.3, 0.2, float("nan")]},
    )
    advice = coach.advise(obs)
    assert advice["source"] == "Mortal v3"
    assert advice["tenpai"] is None and coach.notice


def test_rules_only_recommends_legal_held_tiles_without_duplicate_faces():
    coach = Coach("rules")
    game = Game(42, coach.choose)
    for _ in range(250):
        if game.phase != "playing":
            break
        obs = game.obs
        advice = coach.advise(obs)
        assert advice["index"] == coach.choose(obs)
        choices = game.view()["actions"]
        faces = [
            choices[c["index"]]["tile"]
            for c in advice["candidates"]
            if choices[c["index"]]["type"] == "dahai"
        ]
        assert len(faces) == len(set(faces))
        game.play(advice["index"])
    assert game.phase == "round_end"

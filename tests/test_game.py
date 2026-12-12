"""Game invariants and reproducible boundary hands for RiichiEnv 0.4.12."""

import json
import random
from collections import Counter

import pytest
from riichienv import ActionType as T

from quehun.game import Game, describe_actions, tile, tile_name
from quehun.ranking import GOLD_SOUTH


def special(obs):
    """Choose calls, declarations and wins, else the first physical discard."""
    return next(
        (i for i, a in enumerate(obs.legal_actions()) if a.action_type not in (T.Pass, T.Discard)),
        0,
    )


def select(game, kind):
    return next(a["index"] for a in game.view()["actions"] if a["type"] == kind)


def check_mask(obs):
    assert [e["type"] for e in obs.events[:2]] == ["start_game", "start_kyoku"]
    assert not any(e["type"] in {"end_game", "end_kyoku", "start_kyoku"} for e in obs.events[2:])
    for seat, hand in enumerate(obs.events[1]["tehais"]):
        if seat != obs.player_id:
            assert hand == ["?"] * 13 and not obs.hands[seat]
        else:
            assert "?" not in hand
    for event in obs.events:
        if event["type"] == "tsumo":
            assert (event["pai"] == "?") == (event["actor"] != obs.player_id)


def assert_table(game):
    view = game.view()
    json.dumps(view, allow_nan=False)
    assert set(view) == {
        "phase",
        "round",
        "honba",
        "kyotaku",
        "remaining",
        "dealer",
        "dora",
        "players",
        "hand",
        "drawn",
        "actions",
        "result",
        "declaring",
        "last_discard",
    }
    assert 0 <= view["remaining"] <= 69
    assert len(view["hand"]) == view["players"][game.human]["count"]
    assert "?" not in view["hand"]
    assert sum(p["score"] for p in view["players"]) + 1000 * view["kyotaku"] == 100_000
    for player in view["players"]:
        assert set(player) == {"seat", "wind", "score", "count", "riichi", "river", "melds"}
    if game.obs is None:
        assert game.phase in ("round_end", "game_end")
        assert view["result"] and not view["actions"]
        return view

    obs = game.obs
    check_mask(obs)
    assert len(view["actions"]) == len(obs.legal_actions()) > 1
    assert view["actions"] == describe_actions(obs)
    assert [tile(t) for t in obs.dora_indicators] == view["dora"]
    assert Counter(map(tile, obs.hand)) == Counter(view["hand"])
    # Compare the masked event projection with the engine, never expose this
    # reference data through the policy callback or game.view().
    assert view["remaining"] == len(game._env.wall) - 14
    for seat, player in enumerate(view["players"]):
        assert player["seat"] == seat
        assert player["count"] == len(game._env.hands[seat])
        assert player["riichi"] == obs.riichi_declared[seat]
        assert [d["tile"] for d in player["river"]] == list(map(tile, obs.discards[seat]))
        assert sorted(sorted(m["tiles"]) for m in player["melds"]) == sorted(
            sorted(map(tile, m.tiles)) for m in obs.melds[seat]
        )
    for action in view["actions"]:
        if action["type"] == "dahai":
            assert action["tile"] == view["hand"][action["slot"]]
        else:
            assert action["slot"] is None
    return view


def test_mjai_tiles_and_red_fives():
    assert [tile(t) for t in range(108, 136, 4)] == list("ESWNPFC")
    assert [tile(16), tile(52), tile(88)] == ["5mr", "5pr", "5sr"]
    assert tile_name("5mr") == "赤五万"
    assert len(set(map(tile, range(136)))) == 37
    for bad in (-1, 136):
        with pytest.raises(ValueError):
            tile(bad)


def test_slot_preserves_tsumogiri_and_red_five():
    view = Game(5, special).view()
    copies = [a for a in view["actions"] if a["tile"] == "F"]
    assert [(a["slot"], a["tsumogiri"]) for a in copies] == [(12, False), (13, True)]
    view = Game(25, special).view()
    assert {a["tile"] for a in view["actions"] if a["tile"].startswith("5m")} == {"5m", "5mr"}


@pytest.mark.parametrize("bad", [-1, 14, 3.0, True, None, "0"])
def test_invalid_actions_leave_game_unchanged(bad):
    game = Game(42, special)
    before = game.view()
    with pytest.raises(ValueError):
        game.play(bad)
    with pytest.raises(ValueError):
        game.next_round()
    assert game.view() == before


def test_rival_declaration_already_visible_in_call_window():
    # Found during a 750-match random-policy run. RiichiEnv does not emit
    # reach_accepted until after the other players answer this discard.
    game = Game(23553, special, human=1)
    view = assert_table(game)
    assert view["last_discard"] == {"seat": 0, "tile": "9m"}
    assert view["players"][0]["riichi"]
    assert view["players"][0]["river"][-1]["riichi"]
    assert view["kyotaku"] == 0
    game.play(select(game, "none"))
    assert game.view()["kyotaku"] == 1


def test_reach_discard_then_hora_scores_deposit_once():
    game = Game(2387, special)
    game.play(select(game, "reach"))
    view = assert_table(game)
    assert view["declaring"] and [a["tile"] for a in view["actions"]] == ["4m", "6m"]
    game.play(0)
    view = assert_table(game)
    assert view["players"][0]["score"] == 24000 and view["kyotaku"] == 1
    assert {a["type"] for a in view["actions"]} == {"hora", "none"}
    game.play(select(game, "hora"))
    result = assert_table(game)
    assert result["kyotaku"] == 0
    assert result["result"]["deltas"] == [9600, 0, -9600, 0]
    assert result["players"][0]["score"] == 34600
    assert "荣和" in result["result"]["title"]


def test_abortive_draw_pauses_before_new_hand_even_on_dealer_repeat():
    game = Game(158, special)
    before = game.view()
    game.play(select(game, "ryukyoku"))
    after = assert_table(game)
    assert after["phase"] == "round_end" and after["hand"] != []
    assert after["round"] == "东一局" and after["honba"] == 0
    assert after["result"] == {"title": "九种九牌", "deltas": [0] * 4}
    assert Counter(before["hand"]) == Counter(after["hand"])
    with pytest.raises(ValueError):
        game.play(0)
    after["hand"].clear()
    assert game.view()["hand"]  # callers cannot mutate the frozen settlement
    game.next_round()
    view = assert_table(game)
    assert view["round"] == "东一局" and view["honba"] == 1
    assert view["hand"] != before["hand"]


def test_four_winds_draw_keeps_the_completed_rivers():
    def discard_east(obs):
        return next(
            i for i, a in enumerate(obs.legal_actions()) if a.tile is not None and tile(a.tile) == "E"
        )

    game = Game(618, discard_east)
    game.play(discard_east(game.obs))
    view = assert_table(game)
    assert game.phase == "round_end" and view["result"]["title"] == "四风连打"
    assert [p["river"][0]["tile"] for p in view["players"]] == ["E"] * 4


def test_chi_resp_and_meld_river_link():
    game = Game(52, special, human=1)
    before = assert_table(game)
    chis = [a for a in before["actions"] if a["type"] == "chi"]
    assert len({a["label"] for a in chis}) == 2
    game.play(chis[0]["index"])
    after = assert_table(game)
    assert after["last_discard"] is None and after["drawn"] is None
    assert after["players"][0]["river"][-1]["called"]
    assert after["players"][1]["melds"] == [{"type": "chi", "tiles": ["4m", "5m", "6m"]}]
    assert all(a["type"] == "dahai" for a in after["actions"])


@pytest.mark.parametrize(("seed", "actor", "kind"), [(69, 0, "ankan"), (209, 1, "daiminkan")])
def test_kan_draws_replacement_and_decreases_wall(seed, actor, kind):
    game = Game(seed, special, human=actor)
    before = game.view()
    game.play(select(game, kind))
    view = assert_table(game)
    assert view["remaining"] == before["remaining"] - 1
    assert view["drawn"] == view["hand"][-1]
    assert len(view["players"][actor]["melds"][0]["tiles"]) == 4
    assert view["players"][actor]["melds"][0]["type"] == kind


def test_final_draw_deposit_assigned_before_rank_points():
    game = Game(22, special, human=3)
    while game.phase != "game_end":
        if game.obs is not None:
            game.play(special(game.obs))
        else:
            game.next_round()
    view = assert_table(game)
    scores = [p["score"] for p in view["players"]]
    assert view["kyotaku"] == 0 and scores == [21000, 24000, 22200, 32800]
    assert view["result"] == {"title": "荒牌流局", "deltas": [-1000, -1000, -1000, 4000]}
    assert game._env.ranks() == [4, 2, 3, 1]
    assert GOLD_SOUTH["雀杰", 1].points(scores, game.human) == 103
    assert game.fork().view() == view
    with pytest.raises(ValueError):
        game.next_round()
    with pytest.raises(ValueError):
        game.play(0)


def test_seed_replays_are_isolated_and_deterministic():
    left, right = Game(42, special), Game(42, special)
    opening = left.view()
    assert opening != Game(43, special).view()
    for _ in range(40):
        before = right.view()
        if left.obs is None:
            left.next_round()
            assert right.view() == before
            right.next_round()
        else:
            index = special(left.obs)
            left.play(index)
            assert right.view() == before
            right.play(index)
        assert left.view() == right.view()


def test_checkpoint_before_action_and_before_next_round():
    game = Game(158, special)
    backup = game.fork()
    opening = game.view()
    game.play(select(game, "ryukyoku"))
    assert backup.view() == opening
    backup.play(select(backup, "ryukyoku"))
    assert backup.view() == game.view()
    saved_result = backup.fork()
    backup.next_round()
    assert saved_result.view() == game.view()
    game.next_round()
    for _ in range(10):
        assert game.view() == backup.view()
        game.play(special(game.obs))
        backup.play(special(backup.obs))


@pytest.mark.parametrize("seat", range(4))
def test_full_hanchan_every_seat(seat):
    def policy(obs):
        check_mask(obs)
        return special(obs)

    game = Game(42, policy, human=seat)
    results = []
    for _ in range(500):
        view = assert_table(game)
        if game.obs is not None:
            game.play(policy(game.obs))
            continue
        results.append(view["result"]["deltas"])
        if game.phase == "game_end":
            break
        game.next_round()
    assert game.phase == "game_end" and len(results) == 9
    assert [p["score"] for p in view["players"]] == [35700, 22900, 22900, 18500]
    for i, p in enumerate(view["players"]):
        assert p["score"] == 25000 + sum(deltas[i] for deltas in results)


@pytest.mark.slow
def test_randomized_policy_with_calls_and_passes():
    rng = random.Random(23456789)

    def policy(obs):
        actions = obs.legal_actions()
        by_type = {a.action_type: i for i, a in enumerate(actions)}
        for kind in (T.Tsumo, T.Ron, T.KyushuKyuhai, T.Riichi, T.Ankan, T.Daiminkan, T.Kakan):
            if kind in by_type:
                return by_type[kind]
        return rng.randrange(len(actions))

    for seed in range(8):
        game = Game(seed, policy, human=seed % 4)
        while game.phase != "game_end":
            assert_table(game)
            if game.obs is None:
                game.next_round()
            else:
                game.play(policy(game.obs))
        assert_table(game)

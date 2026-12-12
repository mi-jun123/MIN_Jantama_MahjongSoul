"""Integration tests with verified local weights. No remote model access during tests."""

import math
from copy import deepcopy
from statistics import quantiles
from time import perf_counter
from types import SimpleNamespace

import pytest
from riichienv import Action
from riichienv import ActionType as A

from quehun.game import Game
from quehun.mortal import ModelError, MortalPolicy
from quehun.mortal.artifacts import POLICY, TENPAI, Artifact, model_dir

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def policy():
    if not (model_dir() / POLICY.filename).is_file():
        pytest.skip("Install optional models with python scripts/setup_model.py")
    return MortalPolicy()


def assert_ranking(policy, obs):
    ranked = policy.rank(obs)
    assert sorted(i for i, _ in ranked) == list(range(len(obs.legal_actions())))
    assert all(isinstance(q, float) and math.isfinite(q) for _, q in ranked)
    assert ranked == sorted(ranked, key=lambda item: -item[1])
    return ranked


def test_onnx_matches_golden_decision(policy):
    obs = Game(seed=1, choose=lambda o: 0).obs
    first, second, *_ = assert_ranking(policy, obs)
    assert obs.legal_actions()[first[0]].tile == 36  # 1p
    assert first[1] == pytest.approx(0.152135, abs=0.001)
    assert first[1] > second[1]


def test_missing_and_corrupt_optional_model_keep_decisions(policy, monkeypatch, tmp_path):
    obs = Game(seed=1, choose=lambda o: 0).obs
    # Reuse the trusted decision model while isolating the optional model's path.
    monkeypatch.setattr("quehun.mortal.policy.TENPAI", Artifact(str(tmp_path / "bad.onnx"), 1, "0" * 64))
    for installed in (False, True):
        if installed:
            (tmp_path / "bad.onnx").write_bytes(b"!")
        limited = MortalPolicy()
        assert limited.tenpai(obs) is None
        assert limited.rank(obs) == policy.rank(obs)


def test_tsumogiri_tie_and_red_five_are_separate(policy):
    obs = Game(seed=5, choose=lambda o: 0).obs
    copies = [
        (obs.legal_actions()[i].tile, q)
        for i, q in assert_ranking(policy, obs)
        if obs.legal_actions()[i].tile // 4 == obs.drawn_tile // 4
    ]
    assert len(copies) == 2 and copies[0][0] == obs.drawn_tile
    assert copies[0][1] == copies[1][1]

    obs = Game(seed=54, choose=lambda o: 0).obs
    q = {obs.legal_actions()[i].tile: value for i, value in assert_ranking(policy, obs)}
    assert q[52] != q[54]


def test_riichi_discard_and_kan_supplement_draw(policy):
    for seed, kind in ((2387, A.RIICHI), (69, A.ANKAN), (158, A.KYUSHU_KYUHAI)):
        game = Game(seed=seed, choose=lambda o: 0)
        ranked = assert_ranking(policy, game.obs)
        index = next(i for i, _ in ranked if game.obs.legal_actions()[i].action_type == kind)
        game.play(index)
        if kind == A.KYUSHU_KYUHAI:
            assert game.phase == "round_end"
        else:
            assert_ranking(policy, game.obs)
            if kind == A.RIICHI:
                assert game.view()["declaring"]
                assert len(game.obs.legal_actions()) == 2
            else:
                assert game.obs.drawn_tile is not None and len(game.view()["dora"]) == 2


def test_two_kans_use_a_second_inference(policy):
    hand = [0, 1, 2, 3, 40, 41, 42, 43, 72, 76, 80, 89, 68, 28]
    actions = [Action(A.DISCARD, tile) for tile in hand]
    actions += [Action(A.ANKAN, t, list(range(t, t + 4))) for t in (0, 40)]
    starting = ["1m"] * 4 + ["2p"] * 4 + ["1s", "2s", "3s", "5s", "9p"]
    events = [
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "dora_marker": "9s",
            "honba": 0,
            "kyoku": 1,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000] * 4,
            "tehais": [starting] + [["?"] * 13] * 3,
        },
        {"type": "tsumo", "actor": 0, "pai": "8m"},
    ]
    obs = SimpleNamespace(
        events=events, player_id=0, hand=hand, legal_actions=lambda: actions, drawn_tile=28
    )
    ranked = assert_ranking(policy, obs)
    # Same first-stage kan Q. Second-stage scoring prefers 2p over first-listed 1m.
    assert [i for i, _ in ranked[:2]] == [15, 14]
    assert ranked[0][1] == ranked[1][1]


def test_private_information_and_inconsistent_history(policy):
    # Seat 0 discards 5m. Seat 1 can chi or pass.
    obs = Game(seed=1, human=1, choose=lambda o: 0).obs
    assert {a.action_type for a in obs.legal_actions()} == {A.CHI, A.PASS}
    expected = assert_ranking(policy, obs)
    expected_waits = policy.tenpai(obs)
    events = deepcopy(obs.events)
    events[1]["tehais"][0] = ["1m"] * 13
    events[2]["pai"] = "C"
    alt = SimpleNamespace(
        player_id=1, hand=obs.hand, events=events, legal_actions=obs.legal_actions, drawn_tile=None
    )
    assert policy.rank(alt) == expected
    assert policy.tenpai(alt) == expected_waits
    alt.hand.pop()
    with pytest.raises(ModelError):
        policy.rank(alt)


def test_tenpai_outputs_and_latency(policy):
    if not (model_dir() / TENPAI.filename).is_file():
        pytest.skip("Tenpai model not installed")
    obs = Game(seed=1, choose=lambda o: 0).obs
    data = policy.tenpai(obs)
    assert len(data["tenpai"]) == 3
    assert len(data["waits"]) == 3 and all(len(row) == 34 for row in data["waits"])
    assert len(data["any_wait"]) == 34
    for row in [*data["waits"], data["tenpai"], data["any_wait"]]:
        assert all(type(p) is float and 0 <= p <= 1 for p in row)
    durations = []
    for _ in range(20):
        start = perf_counter()
        policy.rank(obs)
        policy.tenpai(obs)
        durations.append(perf_counter() - start)
    assert quantiles(durations, n=20, method="inclusive")[-1] < 0.5


@pytest.mark.slow
def test_full_hanchan_through_game(policy):
    def choose(obs):
        return assert_ranking(policy, obs)[0][0]

    game = Game(seed=1, choose=choose)
    seen = set()
    while game.phase != "game_end":
        seen.add(game.view()["round"])
        if game.phase == "round_end":
            game.next_round()
        else:
            game.play(choose(game.obs))
    assert {"东一局", "南一局"} <= seen
    assert sum(p["score"] for p in game.view()["players"]) == 100_000

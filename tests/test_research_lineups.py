"""Offline role assignment, decision boundaries and mixed-table integration."""

from types import SimpleNamespace

import pytest
from riichienv import ActionType as A

from quehun.mortal.artifacts import POLICY, model_dir
from quehun.research import audit, dataset
from quehun.research.lineups import MIXED, choose_style, lineup


def test_mixed_seats_rotate_as_a_block_and_cover_all_orders():
    roles = {"mortal", "caller", "rules", "closed"}
    orders = set()
    for seed in (*range(128), 2**64 - 1):
        seats = [lineup(policy, seed) for policy in MIXED]
        orders.add(seats[0])
        for k, row in enumerate(seats):
            assert set(row) == roles and row[k] == "mortal"
            assert row[k:] + row[:k] == seats[0]
            assert {game[k] for game in seats} == roles
        for policy in ("rules", "mortal"):
            assert lineup(policy, seed) == (policy,) * 4
    assert len(orders) == 6


@pytest.mark.parametrize("policy,seed", [("mix4", 1), ("safe", 1), ("mix1", True), ("mix2", 2**64)])
def test_reject_unknown_lineups_and_bad_seeds(policy, seed):
    with pytest.raises(ValueError):
        lineup(policy, seed)


def _action(kind, tile=None, used=()):
    return SimpleNamespace(action_type=kind, tile=tile, consume_tiles=used)


def _reply(kind, tile, used):
    # Two complete sequences, 78s, pair of fives, isolated 9m and the consumed pair.
    return SimpleNamespace(
        player_id=0,
        oya=0,
        round_wind=0,
        melds=[[], [], [], []],
        hand=[*used, 48, 53, 56, 84, 89, 92, 96, 100, 17, 18, 32],
        legal_actions=lambda: [_action(A.PASS), _action(kind, tile, used)],
    )


@pytest.mark.parametrize(
    "kind,tile,used,chosen",
    [
        (A.CHI, 12, (4, 8), 1),  # 234m with an all-simples route
        (A.CHI, 0, (4, 8), 0),  # 123m loses that route
        (A.PON, 126, (124, 125), 1),  # white dragon
        (A.PON, 118, (116, 117), 0),  # west is not the round or seat wind
    ],
)
def test_only_caller_opens_for_a_supported_yaku(kind, tile, used, chosen):
    obs = _reply(kind, tile, used)
    untouched = obs.hand.copy()
    assert choose_style("closed", obs) == 0
    assert choose_style("caller", obs) == chosen
    assert obs.hand == untouched


@pytest.mark.parametrize("role", ["caller", "closed"])
def test_win_precedes_calls_and_riichi(role):
    obs = SimpleNamespace(legal_actions=lambda: [_action(A.PASS), _action(A.PON), _action(A.RON)])
    assert choose_style(role, obs) == 2
    obs.legal_actions = lambda: [_action(A.RIICHI), _action(A.TSUMO)]
    assert choose_style(role, obs) == 1
    obs.legal_actions = lambda: [_action(A.DISCARD), _action(A.RIICHI)]
    assert choose_style(role, obs) == 1


def test_mixed_sources_bound_to_mortal_and_lineup_code(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "version", lambda _: "1.0")
    monkeypatch.setattr(dataset, "DEFAULT_ROOT", tmp_path / "original")
    with pytest.raises(ValueError, match="独立目录"):
        dataset.build_dataset(tmp_path / "original", policy="mix0")
    assert not (tmp_path / "original").exists()
    plain = dataset._provenance("mortal")
    mixed = [dataset._provenance(policy) for policy in MIXED]
    assert len({m["code_sha256"] for m in mixed}) == 1
    assert mixed[0]["code_sha256"] != plain["code_sha256"]
    for meta in mixed:
        assert meta["versions"] == plain["versions"]
        assert meta["model_sha256"] == plain["model_sha256"] == POLICY.sha256
        wrong = dict(meta, seed=0, split="train", decisions=[1] * 4, model_sha256=None)
        with pytest.raises(ValueError, match="模型指纹"):
            dataset._validate_game(wrong, [])


@pytest.mark.parametrize("missing", [True, False])
def test_mortal_failure_aborts_whole_mixed_table(monkeypatch, tmp_path, missing):
    class Broken:
        def rank(self, obs):
            assert obs.player_id == 2
            raise RuntimeError("model failed")

    def load():
        if missing:
            raise RuntimeError("missing model")
        return Broken()

    monkeypatch.setattr(dataset, "version", lambda _: "1.0")
    monkeypatch.setattr("quehun.coach.load_model", load)
    with pytest.raises(RuntimeError, match="降级"):
        dataset.build_dataset(tmp_path, policy="mix2")
    assert not list(tmp_path.rglob("*.json.gz"))


@pytest.mark.model
@pytest.mark.slow
def test_real_mortal_mixed_game_is_replayable_without_role_leakage(tmp_path, monkeypatch):
    if not (model_dir() / POLICY.filename).is_file():
        pytest.skip("Requires verified local Mortal weights")
    roles = lineup("mix3", 0)
    seen = set()
    original = dataset.Coach.choose

    def check_coach(self, obs):
        expected = "mortal" if self.mode == "auto" else "rules"
        assert roles[obs.player_id] == expected
        seen.add(expected)
        return original(self, obs)

    def check_style(style, obs):
        assert roles[obs.player_id] == style
        seen.add(style)
        return choose_style(style, obs)

    monkeypatch.setattr(dataset.Coach, "choose", check_coach)
    monkeypatch.setattr(dataset, "choose_style", check_style)
    report = dataset.build_dataset(tmp_path, policy="mix3")
    assert seen == set(roles)
    assert report["splits"]["train"]["games"] == 1 and report["created"] == 1
    verified = audit.audit_dataset(tmp_path, replay=True, expected_runs=[report])
    assert verified["replay"] and verified["matched_runs"]
    game = next(dataset.iter_games(tmp_path, "train", policy="mix3"))
    for row in game["samples"]:
        assert not {"role", "lineup", "policy", "seed", "label"} & row["input"].keys()
        if roles[row["input"]["seat"]] == "closed":
            action = row["input"]["actions"][row["label"]["action"]]
            assert action["type"] not in {"chi", "pon", "daiminkan"}
    assert dataset.build_dataset(tmp_path, policy="mix3")["reused"] == 1

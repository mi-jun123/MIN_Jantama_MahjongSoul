"""Offline rotation, resumption and uncertainty checks using public game inputs."""

import json
import sqlite3
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from quehun.game import SeatObservation
from quehun.research import arena
from quehun.research.arena import (
    Match,
    Policy,
    paired_summary,
    play_match,
    policy,
    run_arena,
    run_selfplay,
)


def _match(seed, seat, player, opponent):
    return Match(seed, seat, player.name, opponent.name, seat + 1, 0, 8, 0, 0)


def _settings(tmp_path):
    return dict(
        baseline=policy("rules"),
        candidate=policy("safe"),
        opponents=[policy("rules")],
        output=tmp_path / "trial.json",
    )


def test_real_selfplay_fresh_controllers_and_only_own_history(tmp_path):
    players = []

    class Checked:
        def __init__(self):
            self.owner = None
            self.bot = policy("safe").factory()
            players.append(self)

        def choose(self, obs):
            assert isinstance(obs, SeatObservation)
            assert self.owner in (None, obs.player_id)
            self.owner = obs.player_id
            for event in obs.events:
                if event["type"] == "start_kyoku":
                    for seat, hand in enumerate(event["tehais"]):
                        if seat != self.owner:
                            assert hand == ["?"] * 13
                elif event["type"] == "tsumo" and event["actor"] != self.owner:
                    assert event["pai"] == "?"
            return self.bot.choose(obs)

    strategy = Policy("test", Checked, "1")
    report = run_selfplay([42], player=strategy, output=tmp_path / "self.json")
    group = report["groups"]["test"]
    assert len(players) == 16 and all(p.owner is not None for p in players)
    assert (report["matches"], group["seeds"]) == (4, 1)
    assert group["summary"]["mean_place"] == 2.5
    assert group["summary"]["mean_net_points"] == 0
    assert group["summary"]["fourth_rate"] == group["summary"]["first_rate"] == 0.25
    assert group["summary"]["mean_deal_in_loss"] > 0
    assert sorted(s["mean_place"] for s in group["by_seat"]) == [1, 2, 3, 4]
    assert "paired_bootstrap_95" not in group


def test_same_seed_serial_and_parallel_reproduce_identical_scores(tmp_path):
    player = policy("safe")
    a = run_selfplay([123], player=player, output=tmp_path / "serial.json")
    b = run_selfplay([123], player=player, output=tmp_path / "parallel.json", workers=2)
    assert a == b


def test_checkpoint_survives_interrupt_without_repeating_finished_games(monkeypatch, tmp_path):
    seen = []
    interrupted = False

    def run(seed, seat, player, opponent):
        nonlocal interrupted
        if len(seen) == 3 and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        seen.append((seed, seat, player.name, opponent.name))
        return _match(seed, seat, player, opponent)

    monkeypatch.setattr(arena, "play_match", run)
    settings = _settings(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run_arena([2**64 - 1], **settings)
    assert not settings["output"].exists()
    report = run_arena([2**64 - 1], **settings)
    assert len(seen) == len(set(seen)) == 8
    assert [s[1] for s in seen] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert run_arena([2**64 - 1], workers=2, **settings) == report
    assert len(seen) == 8
    assert json.loads(settings["output"].read_text(encoding="utf8")) == report
    assert report["groups"]["rules"]["paired_bootstrap_95"] is None
    assert all(v == 0 for v in report["groups"]["rules"]["candidate_minus_baseline"].values())
    with sqlite3.connect(tmp_path / "trial.sqlite3") as db:
        rows = db.execute("SELECT data FROM arena WHERE id>=0").fetchall()
    db.close()
    assert len(rows) == 8
    for (data,) in rows:
        assert set(json.loads(data)) == {
            "seed",
            "seat",
            "player",
            "opponent",
            "place",
            "net_points",
            "hands",
            "deal_ins",
            "deal_in_loss",
        }
    assert "events" not in json.dumps(report)


def test_resume_rejects_different_seed_or_policy_version(monkeypatch, tmp_path):
    monkeypatch.setattr(arena, "play_match", _match)
    settings = _settings(tmp_path)
    report = run_arena([1], **settings)
    with pytest.raises(ValueError, match="断点"):
        run_arena([2], **settings)
    settings["candidate"] = replace(settings["candidate"], version="v2")
    with pytest.raises(ValueError, match="断点"):
        run_arena([1], **settings)
    assert json.loads(settings["output"].read_text(encoding="utf8")) == report


def test_checkpoint_with_foreign_seat_or_unrelated_report_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(arena, "play_match", _match)
    settings = _settings(tmp_path)
    other = tmp_path / "other.json"
    other.write_text("unrelated", encoding="utf8")
    with pytest.raises(FileExistsError):
        run_arena([1], **(settings | {"output": other}))
    assert other.read_text(encoding="utf8") == "unrelated"
    run_arena([1], **settings)
    with sqlite3.connect(tmp_path / "trial.sqlite3") as db:
        db.execute("UPDATE arena SET data=(SELECT data FROM arena WHERE id=2) WHERE id=0")
    db.close()
    with pytest.raises(ValueError, match="计划"):
        run_arena([1], **settings)


def test_opponent_groups_are_never_pooled(monkeypatch, tmp_path):
    def run(seed, seat, player, opponent):
        item = _match(seed, seat, player, opponent)
        net = 100 if opponent.name == "group_A" else -200
        return replace(item, net_points=net if player.name == "safe" else 0)

    monkeypatch.setattr(arena, "play_match", run)
    settings = _settings(tmp_path)
    settings["opponents"] = [replace(policy("rules"), name=n) for n in ("group_A", "group_B")]
    report = run_arena([5, 9], **settings)
    assert report["matches"] == 32
    assert set(report["groups"]) == {"group_A", "group_B"}
    assert report["groups"]["group_A"]["candidate_minus_baseline"]["mean_net_points"] == 100
    assert report["groups"]["group_B"]["candidate_minus_baseline"]["mean_net_points"] == -200
    settings["opponents"] = [policy("rules"), policy("safe")]
    with pytest.raises(ValueError, match="分开"):
        run_arena([5], **settings)


def test_holdout_and_default_ignored_reports(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(arena, "play_match", _match)
    report = run_arena(
        [4],
        baseline=policy("rules"),
        candidate=policy("rules"),
        opponents=[policy("safe")],
        pool="holdout",
    )
    assert report["experiment"]["pool"] == "holdout"
    assert len(list((tmp_path / "reports").glob("arena-holdout-*.json"))) == 1


def test_paired_interval_resamples_whole_seed_blocks():
    base = [
        Match(seed, seat, "rules", "fixed", seat + 1, 0, 10, 0, 0)
        for seed in range(30)
        for seat in range(4)
    ]
    trial = [replace(row, player="trial", net_points=400 if row.seat == 2 else 0) for row in base]
    report = paired_summary(base, list(reversed(trial)))
    assert report["candidate_minus_baseline"]["mean_net_points"] == 100
    assert report["paired_bootstrap_95"]["mean_net_points"] == [100, 100]
    assert report["paired_bootstrap_95"]["fourth_rate"] == [0, 0]
    assert paired_summary(base[:4], trial[:4])["paired_bootstrap_95"] is None
    for malformed in (
        trial[:-1],
        trial * 2,
        trial[4:],
        [replace(trial[0], opponent="other"), *trial[1:]],
    ):
        with pytest.raises(ValueError):
            paired_summary(base, malformed)


@pytest.mark.parametrize("invalid", [False, -1, 999, 1.5])
def test_illegal_strategy_aborts_before_any_report(invalid, tmp_path):
    invalid_bot = Policy("invalid", lambda: SimpleNamespace(choose=lambda obs: invalid), "v1")
    with pytest.raises(RuntimeError, match="种子 2") as failure:
        run_selfplay([2], player=invalid_bot, output=tmp_path / "bad.json")
    assert isinstance(failure.value.__cause__, ValueError)
    assert not (tmp_path / "bad.json").exists()


def test_never_share_same_instance_or_downgrade_a_model(monkeypatch):
    instance = policy("safe").factory()
    same = Policy("same", lambda: instance, "v1")
    with pytest.raises(ValueError, match="独立"):
        play_match(1, 0, same, same)
    fallback = Policy("fallback", lambda: SimpleNamespace(choose=lambda _: 0, fallbacks=1), "v1")
    with pytest.raises(RuntimeError, match="降级"):
        play_match(1, 0, fallback, fallback)

    def missing():
        raise FileNotFoundError("Missing model")

    monkeypatch.setattr(arena, "MortalPolicy", missing)
    with pytest.raises(FileNotFoundError):
        play_match(1, 0, policy("mortal"), policy("rules"))
    monkeypatch.setattr("quehun.coach.load_model", lambda: None)
    with pytest.raises(RuntimeError, match="降级"):
        play_match(1, 0, Policy("auto", arena.Coach, "v1"), policy("safe"))


def test_multiple_ron_uses_combined_public_loss_once(monkeypatch):
    class Finished:
        phase = "game_end"

        def __init__(self, seed, choose, human):
            assert human == 2

        def view(self):
            return {
                "players": [{"score": s} for s in (35000, 28000, 18500, 18500)],
                "result": {"title": "对家、上家荣和 · 自家放铳", "deltas": [3000, 2000, -5000, 0]},
            }

    monkeypatch.setattr(arena, "Game", Finished)
    row = play_match(7, 2, policy("safe"), policy("safe"))
    assert row.place == 3 and row.net_points == -6500
    assert (row.deal_ins, row.deal_in_loss) == (1, 5000)


def test_candidate_loaded_independently_and_changed_weights_rejected(tmp_path, monkeypatch):
    path = tmp_path / "trial.npz"
    path.write_bytes(b"fixture bytes")
    created = []

    def load(path):
        created.append(path)
        return policy("safe").factory()

    monkeypatch.setitem(sys.modules, "quehun.research.contender", SimpleNamespace(load_contender=load))
    candidate = policy("candidate", model_path=path)
    play_match(1, 0, candidate, candidate)
    assert created == [path] * 4
    path.write_bytes(b"different")
    with pytest.raises(RuntimeError, match="权重已改变"):
        play_match(1, 0, candidate, policy("rules"))


@pytest.mark.parametrize("seeds", [[], [False], [0, 0], [-1], [2**64]])
def test_invalid_seeds_do_not_create_checkpoints(seeds, tmp_path):
    with pytest.raises(ValueError, match="种子"):
        run_arena(seeds, **_settings(tmp_path))
    assert not list(tmp_path.iterdir())

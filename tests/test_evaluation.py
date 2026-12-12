from dataclasses import replace

import pytest

from quehun.coach import Coach
from quehun.evaluation import Match, paired_summary, rotation, simulate
from quehun.ranking import GOLD_SOUTH


def test_same_controller_rotation_produces_one_table():
    bot = Coach("rules")
    profile = GOLD_SOUTH["雀杰", 1]
    seats = [simulate(42, s, bot, bot, profile) for s in range(4)]
    assert sum(s.net for s in seats) == 0
    assert sorted(s.place for s in seats) == [1, 2, 3, 4]
    report = paired_summary(seats, seats)
    assert report["pt_diff"] == report["fourth_rate_diff"] == 0
    assert report["baseline"]["avg_place"] == 2.5
    assert report["paired_bootstrap_95"] is None


def test_aggregate_never_mixes_seeds_or_seats():
    matches = [Match(10, s, "rules", 1, s + 1, 0, 1) for s in range(4)]
    for bad in (matches[::-1], matches[:-1], [*matches, *matches]):
        with pytest.raises(ValueError):
            paired_summary(matches, bad)
    with pytest.raises(ValueError):
        paired_summary(matches * 2, matches * 2)


def test_interval_uses_seeds_not_individual_rotations():
    matches = [Match(seed, s, "rules", 0, s + 1, 0, 1) for seed in range(30) for s in range(4)]
    # The 4-seat difference within every seed is +1. Resampling individual
    # seats would incorrectly return a nonzero interval width.
    candidate = [replace(r, points=(4 if r.seat == 0 else 0)) for r in matches]
    report = paired_summary(matches, candidate)
    assert report["independent_seeds"] == 30
    assert report["pt_diff"] == 1
    assert report["paired_bootstrap_95"]["pt_diff"] == [1, 1]


def test_invalid_model_aborts_experiment(monkeypatch):
    monkeypatch.setattr("quehun.coach.load_model", lambda: None)
    with pytest.raises(RuntimeError, match="模型"):
        simulate(11, 0, Coach("auto"), Coach("rules"), GOLD_SOUTH["雀杰", 2])


def test_report_never_mixes_engines():
    seats = [Match(42, s, "rules", 1, s + 1, 0, 1) for s in range(4)]
    mixed = [*seats[:3], replace(seats[3], engine="model")]
    with pytest.raises(ValueError, match="不同策略"):
        paired_summary(seats, mixed)


@pytest.mark.parametrize("opponents", ["rules", "mortal"])
def test_rotation_uses_the_same_opponents_for_every_seat(monkeypatch, opponents):
    monkeypatch.setattr("quehun.coach.load_model", lambda: object())
    calls = []

    def play(seed, seat, player, rivals, profile):
        calls.append((seed, seat, player.mode, rivals.mode))
        return Match(seed, seat, player.name, 0, seat + 1, 0, 1)

    monkeypatch.setattr("quehun.evaluation.simulate", play)
    profile = GOLD_SOUTH["雀杰", 1]
    first, second = rotation(42, profile=profile, opponents=opponents)
    assert len(first) == len(second) == 4
    assert calls == [
        (42, seat, engine, "auto" if opponents == "mortal" else "rules")
        for seat in range(4)
        for engine in ["rules", "auto"]
    ]
    with pytest.raises(ValueError):
        rotation(42, profile=profile, opponents="unavailable")

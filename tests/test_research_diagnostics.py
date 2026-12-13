"""Synthetic train-only diagnostics, with no model or game archive required."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from quehun.research import dataset
from quehun.research.diagnostics import inspect_demonstrations


def _discard(slot, tile="5m", drawn=False):
    return {"type": "dahai", "tile": tile, "slot": slot, "tsumogiri": drawn}


def _game():
    choices = [
        {"type": "reach", "tile": None},
        _discard(1),
        _discard(0),
        _discard(2, "5mr"),
        _discard(3, drawn=True),
    ]
    response = [{"type": "none", "tile": None}, {"type": "pon", "tile": "5m"}]

    def row(seat, wind, kyoku, actions, choice):
        state = {
            "seat": seat,
            "scores": [25000] * 4,
            "round_wind": wind,
            "kyoku": kyoku,
            "riichi": [False, seat == 3, False, False],
            "actions": actions,
        }
        label = {"score": [35000, 25000, 23000, 17000][seat], "rank": seat + 1, "action": choice}
        return {"input": state, "label": label}

    samples = [
        row(0, "E", 1, choices, 1),
        row(1, "S", 1, choices, 2),
        row(2, "S", 3, choices, 4),
        row(3, "S", 4, [_discard(0), _discard(1, "5mr"), _discard(2, drawn=True)], 0),
        row(3, "W", 1, [_discard(0), _discard(1, drawn=True)], 0),
        row(3, "W", 2, response, 1),
    ]
    return {"meta": {"seed": 0, "decisions": [1, 1, 1, 3]}, "samples": samples, "sha256": "00" * 32}


def test_observation_coverage_duplicates_and_seat_weighting(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "iter_games", lambda *args, **kwargs: [_game()])
    report = inspect_demonstrations(tmp_path)
    assert report["games"] == 1 and report["game_seats"] == 4
    assert report["decisions"] == 6 and report["legal_actions"] == 22
    assert report["observed_action_fraction"] == 6 / 22
    assert report["effective_action_groups"] == 19
    assert report["single_group_decisions"] == 0 and report["multi_group_decisions"] == 6
    counts = report["by_action_type"]
    assert counts["reach"] == {"offered": 3, "chosen": 0}
    assert counts["dahai"] == {"offered": 5, "chosen": 5}
    assert counts["pon"] == {"offered": 1, "chosen": 1}
    assert counts["none"] == {"offered": 1, "chosen": 0}
    for kind in ("chi", "ankan", "kakan", "daiminkan", "ron", "tsumo", "ryukyoku"):
        assert counts[kind] == {"offered": 0, "chosen": 0}
    assert sum(bucket["chosen"] for bucket in counts.values()) == report["decisions"]
    assert report["discard_choices"] == 4
    assert report["duplicate_hand_discard_decisions"] == 3
    assert report["chosen_duplicate_hand_discards"] == 2
    assert report["chosen_first_legal_index"] == report["chosen_lowest_hand_slot"] == 1
    assert report["decision_fourth_rate"] == 0.5 and report["seat_fourth_rate"] == 0.25
    assert report["current_score_mae"] == 6000 and report["constant_fourth_brier"] == 5 / 16
    assert report["decisions_per_game"]["median"] == 6
    assert report["decisions_per_seat"] == dict(min=1, p10=1, median=1, mean=1.5, p90=3, max=3)
    assert report["by_current_rank"]["4"]["current_score_mae"] == 8000
    assert report["by_stage"]["east"]["decisions"] == 1
    assert report["by_stage"]["south_1_to_3"]["decisions"] == 2
    assert report["by_stage"]["south_4_or_later"]["constant_fourth_brier"] == 9 / 16
    assert report["by_riichi_opponents"]["1"]["decision_fourth_rate"] == 1
    encoded = json.dumps(report, allow_nan=False)
    assert "5m" not in encoded and '"seed"' not in encoded and '"samples"' not in encoded


def test_merge_only_hand_copies_and_count_multiple_chi_options_once(tmp_path, monkeypatch):
    game = _game()
    first, second, call = game["samples"][-3:]
    first["input"]["actions"] = [_discard(i) for i in range(3)]
    second["input"]["actions"] = [
        _discard(0),
        _discard(1),
        _discard(2, "7m"),
        _discard(3, "7m"),
        _discard(4, "5mr"),
        _discard(5, drawn=True),
    ]
    call["input"]["actions"].extend(
        {"type": "chi", "tile": "5m", "consumed": pair} for pair in (["3m", "4m"], ["4m", "6m"])
    )
    call["label"]["action"] = 3
    monkeypatch.setattr(dataset, "iter_games", lambda *a, **k: [game])
    report = inspect_demonstrations(tmp_path, policies=("mix3",))
    assert report["legal_actions"] == 13 and report["effective_action_groups"] == 1 + 4 + 4
    assert report["single_group_decisions"] == 1 and report["multi_group_decisions"] == 2
    counts = report["by_action_type"]
    assert counts["chi"] == {"offered": 1, "chosen": 1}
    assert counts["pon"] == {"offered": 1, "chosen": 0}
    assert counts["reach"] == {"offered": 0, "chosen": 0}
    assert counts["dahai"] == {"offered": 2, "chosen": 2}


def test_mixed_tables_count_teacher_only_and_deduplicate_seeds(tmp_path, monkeypatch):
    calls = []
    pace = Mock()

    def games(root, split, *, policy):
        assert root == tmp_path.resolve() and split == "train"
        calls.append(policy)
        yield _game()

    monkeypatch.setattr(dataset, "iter_games", games)
    report = inspect_demonstrations(tmp_path, policies=("mix3", "mix0"), pace=pace)
    assert calls == ["mix0", "mix3"] and pace.checkpoint.call_count >= 2
    assert report["games"] == report["game_seats"] == 2 and report["unique_seeds"] == 1
    assert report["source_sha256"] == dict.fromkeys(calls, hashlib.sha256(bytes(32)).hexdigest())
    assert report["seeds_by_action_type"]["dahai"] == {"offered": 1, "chosen": 1}
    assert report["seeds_by_action_type"]["reach"] == {"offered": 1, "chosen": 0}
    assert report["decisions"] == 4 and report["legal_actions"] == 12
    assert report["decision_fourth_rate"] == 0.75 and report["seat_fourth_rate"] == 0.5
    assert report["chosen_first_legal_index"] == 1 and report["chosen_lowest_hand_slot"] == 0
    assert report["decisions_per_game"]["min"] == 6
    assert report["decisions_per_seat"]["mean"] == 2
    assert set(report["by_current_rank"]) == {"1", "4"}


def test_strata_use_only_current_position_and_opponent_declarations(tmp_path, monkeypatch):
    game = _game()
    state = game["samples"][-1]["input"]
    state["scores"] = [29000, 28000, 27000, 16000]
    state["riichi"] = [True, False, False, False]
    monkeypatch.setattr(dataset, "iter_games", lambda *a, **k: [game])
    report = inspect_demonstrations(tmp_path)
    assert report["by_current_rank"]["1"]["decision_fourth_rate"] == 0.5
    assert report["by_riichi_opponents"]["0"]["fourth_decisions"] == 1


def test_invalid_sources_fail_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "iter_games", lambda *a, **k: pytest.fail("unexpected read"))
    for policies in ((), "mortal", ("rules",), ("mix4",), ("mix1", "mix1"), ("mortal", "../test")):
        with pytest.raises(ValueError):
            inspect_demonstrations(tmp_path, policies=policies)


def test_missing_or_broken_train_files_cannot_be_skipped(tmp_path):
    with pytest.raises(ValueError, match="缺少 mortal"):
        inspect_demonstrations(tmp_path)
    train = tmp_path / "train"
    train.mkdir()
    (train / "mortal-00000000000000000000.json.gz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="无法加载"):
        inspect_demonstrations(tmp_path)

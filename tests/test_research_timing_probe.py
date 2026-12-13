"""Timing evidence is seat-relative, prefix-only and counted once per window."""

import hashlib
from collections import Counter
from types import SimpleNamespace

import pytest

from quehun.research import audit, dataset
from quehun.research import timing_probe as timing


def _discard(actor, tile):
    return {"type": "dahai", "actor": actor, "pai": tile}


def _accepted(actor, tile):
    return [
        {"type": "reach", "actor": actor},
        _discard(actor, tile),
        {"type": "reach_accepted", "actor": actor},
    ]


def _observe(events, codes=("5pr", "9s"), choice=0):
    # Seat two's relative opponents are absolute seats 3, 0, 1, respectively.
    obs = SimpleNamespace(events=[{"type": "start_kyoku"}, *events])
    state = {
        "seat": 2,
        "rivers": [[], [], [], []],
        "riichi_accepted": [False] * 4,
        "actions": [{"type": "dahai", "tile": t} for t in codes] + [{"type": "reach"}],
    }
    for e in events:
        seat = (e["actor"] - 2) % 4
        if e["type"] == "dahai":
            state["rivers"][seat].append({"tile": e["pai"]})
        if e["type"] == "reach_accepted":
            state["riichi_accepted"][seat] = True
    return timing._window(obs, state, choice)


def test_before_acceptance_private_draws_and_same_face_in_own_river_add_nothing():
    pre = [_discard(0, "5p"), *_accepted(3, "P")]
    assert _observe(pre) == {"eligible"}
    assert _observe([*pre, {"type": "tsumo", "actor": 0, "pai": "5p"}]) == {"eligible"}
    assert _observe([*_accepted(3, "5p"), _discard(0, "5p")]) == {"eligible"}
    assert not _observe(_accepted(2, "P"))
    assert not _observe(_accepted(3, "P")[:-1])
    assert not _observe(pre, ("5p", "5p"))


def test_red_fives_share_genbutsu_but_non_discard_actions_have_no_selected_discard():
    events = [*_accepted(3, "P"), _discard(0, "5p")]
    gained = {"eligible", "missing_candidate", "new_all_safe"}
    assert _observe(events) == gained | {"chosen_missing"}
    assert _observe(events, choice=1) == gained
    assert _observe(events, choice=2) == gained
    assert _observe(events, ("5p", "5pr")) == gained | {"chosen_missing", "red_only"}
    assert _observe([*_accepted(3, "P"), _discard(0, "5pr")], ("5p", "9s")) == gained | {
        "chosen_missing"
    }


def test_each_opponent_has_their_own_cutoff_and_common_option_must_be_same_tile():
    events = [*_accepted(3, "P"), _discard(1, "5p"), *_accepted(0, "9s")]
    # 5p passed only for seat 3. Seat 0's declaration discard passed for seat 3
    # and is in seat 0's own river, hence 9s is newly covered against both.
    gained = {"eligible", "missing_candidate", "chosen_missing"}
    assert _observe(events, ("5pr", "8s")) == gained
    assert _observe(events) == gained | {"new_all_safe"}
    assert _observe([*events, _discard(1, "5p")], ("5pr", "8s")) == gained | {"new_all_safe"}
    # One candidate was already supported by both rivers.
    assert _observe([*events, _discard(3, "9s")]) == gained


def test_malformed_prefix_cannot_reuse_a_previous_round():
    obs = SimpleNamespace(events=[*_accepted(3, "P"), {"type": "start_kyoku"}])
    state = {
        "seat": 2,
        "rivers": [[], [], [], []],
        "riichi_accepted": [False, True, False, False],
        "actions": [{"type": "dahai", "tile": t} for t in ("E", "S")],
    }
    with pytest.raises(ValueError, match="立直成立"):
        timing._window(obs, state, 0)


def test_replay_observes_only_checked_current_input_and_move(tmp_path):
    dataset.build_dataset(tmp_path, policy="rules")
    game = next(dataset.iter_games(tmp_path, "train", policy="rules"))
    counts = Counter()

    def observe(obs, state, index):
        assert state["seat"] == obs.player_id and "label" not in state
        assert 0 <= index < len(state["actions"])
        counts.update(timing._window(obs, state, index))

    audit._replay(game, None, observer=observe)
    assert counts["eligible"] > 0 and timing._count_game(game, None) == counts
    game["samples"][0]["input"]["remaining"] = 0
    with pytest.raises(ValueError, match="重放"):
        audit._replay(game, None, observer=lambda *_: pytest.fail("unchecked observation"))


def test_counters_separate_games_from_windows_and_only_read_mortal_train(monkeypatch, tmp_path):
    def games(root, split, *, policy):
        assert root == tmp_path and split == "train" and policy == "mortal"
        for i in range(3):
            yield {
                "meta": {"split": split, "policy": policy},
                "sha256": f"{i:064x}",
                "samples": [None] * 3,
            }

    groups = iter([Counter(eligible=3, missing_candidate=2), Counter(eligible=1), Counter()])
    monkeypatch.setattr(dataset, "iter_games", games)
    monkeypatch.setattr(timing, "_count_game", lambda game, pace: next(groups))
    report = timing.inspect_timing(tmp_path)
    assert report["games"] == 3 and report["samples"] == 9
    assert report["windows"]["eligible"] == 4 and report["games_with"]["eligible"] == 2
    assert report["windows"]["missing_candidate"] == 2 and report["games_with"]["missing_candidate"] == 1
    assert report["windows"]["chosen_missing"] == 0
    digest = hashlib.sha256(b"".join(i.to_bytes(32, "big") for i in range(3)))
    assert report["source_sha256"] == digest.hexdigest()

"""Offline one-move intervention. Only synthetic rows and temporary rules games."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from quehun.coach import Coach
from quehun.research import branch_probe as probe


def _state():
    return {
        "round_wind": "S",
        "kyoku": 3,
        "honba": 1,
        "seat": 2,
        "declaring": False,
        "riichi_accepted": [False, True, False, False],
        "actions": [
            {"type": "dahai", "tile": t, "tsumogiri": i == 3}
            for i, t in enumerate(["5m", "5m", "5mr", "E"])
        ]
        + [{"type": "reach"}],
    }


def test_alternative_uses_only_the_current_move_and_visible_window():
    state = _state()
    assert probe._alternative(state, 0) == 3
    assert probe._alternative(state, 3) == 0
    assert probe._alternative(state, 4) is None
    state["actions"][3]["tile"] = "5m"
    assert probe._alternative(dict(state, round_wind="W"), 0) == 2
    assert probe._alternative(dict(state, round_wind="E"), 0) is None
    assert probe._alternative(dict(state, declaring=True), 0) is None
    assert probe._alternative(dict(state, riichi_accepted=[True, False, False, False]), 0) is None
    assert probe._alternative(dict(state, actions=state["actions"][:2]), 0) is None


class _ReversePool:
    """Simulate out-of-order completion and the pool's ordered reduction."""

    def map(self, fn, tasks):
        assert "<locals>" not in fn.__qualname__
        results = []
        for path, source in reversed(list(tasks)):
            assert path.parent.name == "train" and source == {"policy": "mortal"}
            result = fn((path, source), None)
            checksum, signature, event = result
            assert len(checksum) == 32 and len(signature) == (32 if event else 0)
            assert "samples" not in json.dumps(event)
            results.append(result)
        yield from reversed(results)

    def checkpoint(self):
        pass

    def progress(self, done, total):
        assert 1 <= done <= total


def test_first_eligible_per_training_game_and_first_fourth_transition(monkeypatch, tmp_path):
    checked = []
    continuation = []
    folder = tmp_path / "train"
    folder.mkdir()
    games = {}
    for seed, rank in [(4, 3), (1, 2), (0, 1), (2, 4)]:
        path = folder / probe.dataset._filename("mortal", seed)
        path.touch()
        label = {"action": 0, "score": 23000, "rank": rank}
        early = {"input": dict(_state(), round_wind="E"), "label": label}
        target = {"input": _state(), "label": label}
        games[path] = {
            "meta": {"policy": "mortal", "seed": seed, "split": "train"},
            "samples": [early] if seed == 0 else [early, target, target],
            "sha256": f"{seed:064x}",
        }
    # No mock record for any of these paths, so opening one would fail.
    (folder / probe.dataset._filename("mortal", 5)).touch()
    (folder / probe.dataset._filename("rules", 0)).touch()
    for split in ("validation", "test"):
        (tmp_path / split).mkdir()
        (tmp_path / split / probe.dataset._filename("mortal", 0)).touch()

    def finish(seed, prefix, pace, *, recorded):
        assert checked[-1] == seed
        last = prefix[-1][1]
        assert recorded == 0 and last in (0, 3)
        assert prefix == [(dict(_state(), round_wind="E"), 0), (_state(), last)]
        continuation.append((seed, last))
        actual = (23000, {1: 2, 2: 4, 4: 3}[seed])
        changed = {1: (21000, 2), 2: (31000, 1), 4: (6500, 4)}[seed]
        return (None, None, changed if last else actual, None)

    monkeypatch.setattr(probe.dataset, "_provenance", lambda policy: {"policy": policy})
    monkeypatch.setattr(probe.dataset, "load_game", games.__getitem__)
    monkeypatch.setattr(probe.audit, "_replay", lambda g, p: checked.append(g["meta"]["seed"]))
    monkeypatch.setattr(probe, "_finish", finish)
    result = probe.inspect_branches(tmp_path, limit=4)
    assert checked == [0, 1, 2, 4]
    assert continuation == [(s, i) for s in (1, 2, 4) for i in (0, 3)]
    assert result["games"] == 4 and result["eligible_games"] == 3
    assert result["controls_matched"] == 3
    assert result["score_changed"] == 3 and result["rank_changed"] == 2
    assert result["left_fourth"] == result["entered_fourth"] == 1
    event = result["first_fourth_change"]
    assert event["seed"] == 2 and event["seat"] == 2
    assert event["recorded"] == {"action": "5m", "tsumogiri": False, "score": 23000, "rank": 4}
    assert event["alternative"] == {"action": "E", "tsumogiri": True, "score": 31000, "rank": 1}
    digest = hashlib.sha256(b"".join(i.to_bytes(32, "big") for i in (0, 1, 2, 4)))
    assert result["source_sha256"] == digest.hexdigest()
    prefix = probe.inspect_branches(tmp_path, limit=2)
    assert prefix["first_fourth_change"] is None
    checked.clear()
    parallel = probe.inspect_branches(tmp_path, limit=4, pool=_ReversePool(), preview=2)
    assert checked == [4, 2, 1, 0]
    assert parallel == {**result, "preview": prefix}
    assert probe.inspect_branches(tmp_path, limit=4, preview=2) == parallel
    monkeypatch.setattr(probe, "_finish", lambda *a, **kw: [(24000, 2)] * 4)
    with pytest.raises(ValueError, match="对照"):
        probe.inspect_branches(tmp_path, limit=2, pool=_ReversePool())
    monkeypatch.setattr(probe.dataset, "_provenance", lambda policy: {"policy": "rules"})
    with pytest.raises(ValueError, match="生成环境"):
        probe.inspect_branches(tmp_path, limit=1)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_limit_checked_before_opening_data(tmp_path, limit):
    with pytest.raises(ValueError, match="上限"):
        probe.inspect_branches(tmp_path, limit=limit)


def test_preview_and_pool_checked_before_opening_data(tmp_path):
    with pytest.raises(ValueError, match="同时"):
        probe.inspect_branches(tmp_path, pace=object(), pool=_ReversePool())
    for preview in (-1, True, 1.2, 33):
        with pytest.raises(ValueError, match="预览"):
            probe.inspect_branches(tmp_path, preview=preview)
    with pytest.raises(ValueError, match="没有"):
        probe.inspect_branches(tmp_path)


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    root = tmp_path_factory.mktemp("rules")
    probe.dataset.build_dataset(root, first_seed=0, policy="rules")
    return next(probe.dataset.iter_games(root, "train", policy="rules"))


def test_checked_prefix_and_changed_discard_really_reach_the_next_seat(game, monkeypatch):
    rules = Coach("rules")
    observed = []

    def choose(obs):
        if not observed and any(e["type"] == "dahai" for e in obs.events):
            observed.append(next(e["pai"] for e in obs.events if e["type"] == "dahai"))
        return rules.choose(obs)

    stand_in = SimpleNamespace(choose=choose, model=object(), fallbacks=0)
    monkeypatch.setattr(probe, "Coach", lambda mode: stand_in)
    row = game["samples"][0]
    state, recorded = row["input"], row["label"]["action"]
    actions = state["actions"]
    change = next(
        i
        for i, a in enumerate(actions)
        if a["type"] == "dahai" and a["tile"] != actions[recorded]["tile"]
    )
    control = probe._finish(0, [(state, recorded)], None, recorded=recorded)
    for sample in game["samples"]:
        label = sample["label"]
        assert control[sample["input"]["seat"]] == (label["score"], label["rank"])
    observed.clear()
    score, rank = probe._finish(0, [(state, change)], None, recorded=recorded)[state["seat"]]
    assert observed == [actions[change]["tile"]] and rank in range(1, 5) and score % 100 == 0
    bad = dict(state, actions=list(reversed(actions)))
    with pytest.raises(ValueError, match="前缀"):
        probe._finish(0, [(bad, change)], None, recorded=recorded)
    with pytest.raises(ValueError, match="教师动作"):
        probe._finish(0, [(state, recorded)], None, recorded=change)


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_model_or_mid_game_fallback_discards_branch(game, monkeypatch, missing):
    stand_in = SimpleNamespace(model=None if missing else object(), fallbacks=0)

    def degrade(obs):
        if any(e["type"] == "dahai" for e in obs.events):
            stand_in.fallbacks += 1
        return 0

    stand_in.choose = degrade
    monkeypatch.setattr(probe, "Coach", lambda mode: stand_in)
    with pytest.raises(RuntimeError, match="降级"):
        probe._finish(0, [(game["samples"][0]["input"], 0)], None, recorded=0)

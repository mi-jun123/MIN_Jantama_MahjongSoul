"""End-to-end local data generation, visibility, legal slots and interruption safety."""

import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from quehun.coach import Coach
from quehun.game import Game, SeatObservation, describe_actions
from quehun.mortal.artifacts import POLICY, model_dir
from quehun.research import dataset as ds

_CLI = Path(__file__).resolve().parents[1] / "scripts" / "build_dataset.py"


@pytest.fixture(scope="module")
def game_file(tmp_path_factory):
    root = tmp_path_factory.mktemp("rules")
    report = ds.build_dataset(root)
    assert report["games"] == report["created"] == 1
    (path,) = root.glob("*/*.json.gz")
    return path


@pytest.fixture(scope="module")
def game(game_file):
    return ds.load_game(game_file)


def _rehash(meta, samples):
    # Independent implementation of the documented wire format, so a bad
    # payload can have a valid checksum and still fail semantic checks.
    def encode(obj):
        return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

    payload = {"meta": meta, "samples": samples}
    payload["sha256"] = hashlib.sha256(encode(payload)).hexdigest()
    return encode(payload)


def test_all_four_seats_match_replayed_nonforced_decisions_and_terminal_labels(game, game_file):
    rows = iter(game["samples"])
    coach = Coach("rules")
    counts = Counter()
    kinds = set()
    accepted = pending = False

    def check(obs):
        nonlocal accepted, pending
        row = next(rows)
        f, label = row["input"], row["label"]
        seat = obs.player_id
        assert len(obs.legal_actions()) == len(f["actions"]) > 1
        assert f == ds.visible_input(obs) and f["seat"] == seat
        assert f["scores"] == [obs.scores[(seat + i) % 4] for i in range(4)]
        for actual, action in zip(f["actions"], describe_actions(obs), strict=True):
            kinds.add(actual["type"])
            assert all(actual[k] == action[k] for k in ("tile", "consumed", "tsumogiri", "slot"))
            if action["type"] == "dahai":
                assert f["hand"][actual["slot"]] == actual["tile"]
        if f["declaring"]:
            assert f["riichi"][0] and not f["riichi_accepted"][0]
            pending = True
        accepted |= any(f["riichi_accepted"])
        counts[seat] += 1
        assert label["action"] == coach.choose(obs)
        return label["action"]

    match = Game(0, check)
    while match.phase != "game_end":
        if match.phase == "round_end":
            match.next_round()
        else:
            match.play(check(match.obs))
    assert next(rows, None) is None
    assert accepted and pending and {"dahai", "chi", "pon", "ron", "tsumo", "reach", "none"} <= kinds
    assert game["meta"]["decisions"] == [counts[i] for i in range(4)]
    assert all(counts[i] > 0 for i in range(4))
    scores = [p["score"] for p in match.view()["players"]]
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    for row in game["samples"]:
        seat = row["input"]["seat"]
        assert row["label"]["rank"] == order.index(seat) + 1
        assert row["label"]["score"] == scores[seat]
        assert row.keys() == {"input", "label"}
        assert row["label"].keys() == {"action", "score", "rank"}
    assert gzip.decompress(game_file.read_bytes()) == _rehash(game["meta"], game["samples"])
    assert ds._ranks([23000, 27000, 23000, 27000]) == [3, 1, 4, 2]


def test_projection_does_not_include_events_unseen_tiles_or_future():
    coach = Coach("rules")
    match = Game(0, coach.choose)
    match.play(coach.choose(match.obs))
    obs = match.obs
    expected = ds.visible_input(obs)
    history = deepcopy(obs.events)
    changed = 0
    for event in history:
        event["unknown_private_field"] = "never-export"
        if event["type"] == "start_kyoku":
            for seat, hand in enumerate(event["tehais"]):
                if seat != obs.player_id:
                    hand[:] = ["never-export"] * 13
        if event["type"] == "tsumo" and event["actor"] != obs.player_id:
            event["pai"] = "never-export"
            changed += 1
    assert changed
    modified = SeatObservation(obs, history)
    assert ds.visible_input(modified) == expected
    assert not {"tehais", "events", "seed", "label", "rank", "pt", "wall", "result"} & expected.keys()
    assert "never-export" not in json.dumps(expected)
    history.append({"type": "hora", "actor": 0})
    with pytest.raises(ValueError):
        ds.visible_input(modified)


def test_red_and_normal_fives_and_tsumogiri_are_distinct():
    f = ds.visible_input(Game(54, lambda _: 0).obs)
    fives = [a for a in f["actions"] if a["tile"] in {"5p", "5pr"}]
    assert {a["tile"] for a in fives} == {"5p", "5pr"}
    assert len({a["slot"] for a in fives}) == len(fives)
    f = ds.visible_input(Game(5, lambda _: 0).obs)
    same = [a for a in f["actions"] if a["tile"] == f["drawn"]]
    assert {a["tsumogiri"] for a in same} == {True, False}
    assert len({a["slot"] for a in same}) == len(same)


def test_engine_kuikae_excludes_slot_and_validator_rejects_reinsertion():
    decisions = []

    def choose(obs):
        f = ds.visible_input(obs)
        decisions.append(f)
        return next((i for i, a in enumerate(f["actions"]) if a["type"] == "chi"), 0)

    match = Game(0, choose)
    match.play(choose(match.obs))
    f = next(
        f
        for f in decisions
        if f["drawn"] is None
        and f["melds"][0]
        and f["actions"][0]["type"] == "dahai"
        and len(f["actions"]) < len(f["hand"])
    )
    ds.validate_input(f)
    assert f["hand"][0] == "2m" and all(a["slot"] != 0 for a in f["actions"])
    f["actions"].append(dict(f["actions"][0], tile="2m", slot=0))
    with pytest.raises(ValueError, match="食替"):
        ds.validate_input(f)


@pytest.mark.parametrize("announcing", [False, True])
def test_riichi_does_not_mix_with_call_response(game, announcing):
    state = deepcopy(
        next(
            f
            for row in game["samples"]
            if not (f := row["input"])["melds"][0]
            and f["rivers"][0]
            and not f["riichi"][0]
            and any(a["type"] in {"chi", "pon", "daiminkan"} for a in f["actions"])
        )
    )
    ds.validate_input(state)
    state["riichi"][0] = True
    if announcing:
        state["declaring"] = True
    else:
        state["riichi_accepted"][0] = True
        state["rivers"][0][-1]["riichi"] = True
    with pytest.raises(ValueError, match="立直"):
        ds.validate_input(state)
    if not announcing:
        # Only ron and pass remain possible responses. Replay verifies the actual wait.
        skip = next(a for a in state["actions"] if a["type"] == "none")
        state["actions"] = [skip, dict(skip, type="ron", tile=state["last_discard"]["tile"])]
        ds.validate_input(state)


def test_no_second_riichi_or_open_hand_riichi(game):
    for condition in ("declared", "open"):
        state = deepcopy(
            next(
                f
                for row in game["samples"]
                if (f := row["input"])["drawn"]
                and (
                    f["riichi_accepted"][0]
                    if condition == "declared"
                    else any(m["type"] != "ankan" for m in f["melds"][0])
                )
            )
        )
        ds.validate_input(state)
        state["actions"].append(
            {"type": "reach", "tile": None, "slot": None, "consumed": [], "tsumogiri": False}
        )
        with pytest.raises(ValueError, match="立直"):
            ds.validate_input(state)


@pytest.mark.parametrize(
    "field,value",
    [
        ("seat", False),
        ("hand", ["?"] * 14),
        ("hands", [[], [], [], []]),
        ("events", []),
        ("scores", [25000] * 3),
        ("remaining", 71),
        ("riichi", [1, 0, 0, 0]),
        ("indicators", ["5mr", "5mr"]),
        ("kyoku", 0),
        ("drawn", "E"),
        ("actions", []),
    ],
)
def test_projection_rejects_hidden_or_malformed_fields(game, field, value):
    with pytest.raises(ValueError):
        ds.validate_input({**game["samples"][0]["input"], field: value})


@pytest.mark.parametrize(
    "mutation",
    [
        {"slot": True},
        {"slot": 1},
        {"tsumogiri": True},
        {"tile": "?"},
        {"type": "secret"},
        {"ev": 123},
    ],
)
def test_strict_legal_slot_and_action_keys(game, mutation):
    f = deepcopy(game["samples"][0]["input"])
    f["actions"][0].update(mutation)
    with pytest.raises(ValueError):
        ds.validate_input(f)


@pytest.mark.parametrize(
    "failure",
    ["duplicate", "checksum", "gzip", "label", "version", "extra", "seed", "action", "partial", "rank"],
)
def test_loader_rejects_corruption_even_with_recomputed_checksum(tmp_path, game_file, game, failure):
    path = tmp_path / game_file.parent.name / game_file.name
    path.parent.mkdir()
    rows = game["samples"].copy()
    rows[0] = deepcopy(rows[0])
    meta = deepcopy(game["meta"])
    if failure == "version":
        meta["version"] = True
    if failure == "seed":
        meta["seed"] = 3
    if failure == "partial":
        rows.pop()
    if failure == "action":
        rows[0]["label"]["action"] = len(rows[0]["input"]["actions"])
    if failure == "label":
        rows[0]["label"]["action"] = False
    if failure == "rank":
        rows[0]["label"]["rank"] = 1
    if failure == "extra":
        rows[0]["input"]["actions"][0]["future"] = False
    raw = _rehash(meta, rows)
    if failure == "duplicate":
        raw = raw.replace(b'{"meta":', b'{"meta":{},"meta":', 1)
    if failure == "checksum":
        raw = raw.replace(b'"score":29800', b'"score":29900', 1)
    data = gzip.compress(raw, compresslevel=1)
    path.write_bytes(data[:-5] if failure == "gzip" else data)
    with pytest.raises(ValueError):
        ds.load_game(path)


def test_copied_game_cannot_migrate_split_or_change_identity(tmp_path, game_file):
    wrong = tmp_path / "test" / game_file.name
    wrong.parent.mkdir()
    wrong.write_bytes(game_file.read_bytes())
    with pytest.raises(ValueError, match="分区"):
        list(ds.iter_samples(tmp_path, "test"))
    renamed = tmp_path / "train" / "rules-duplicate.json.gz"
    renamed.parent.mkdir()
    renamed.write_bytes(game_file.read_bytes())
    with pytest.raises(ValueError, match="文件名"):
        list(ds.iter_games(tmp_path, "train"))


def test_cli_parallel_matches_single_process_and_verified_resume(tmp_path, game_file):
    args = [sys.executable, str(_CLI), "--root", str(tmp_path), "--seeds", "2", "--workers", "2"]
    result = json.loads(subprocess.check_output(args))
    assert result["created"] == 2 and result["reused"] == 0
    path = tmp_path / game_file.parent.name / game_file.name
    assert path.read_bytes() == game_file.read_bytes()
    resumed = ds.build_dataset(tmp_path, seeds=2)
    assert resumed["created"] == 0 and resumed["reused"] == 2
    assert resumed["sha256"] == result["sha256"]
    assert result["samples"] == sum(1 for _ in ds.iter_samples(tmp_path, "train", policy="rules"))
    assert list(ds.iter_samples(tmp_path, "train", policy="mortal")) == []
    path.write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="seed=0"):
        ds.build_dataset(tmp_path)
    assert path.read_bytes() == b"damaged"


def test_interruption_keeps_only_complete_games_and_can_resume(tmp_path, monkeypatch):
    publish = ds._publish

    def fail_second(path, raw):
        if path.name.endswith("1.json.gz"):
            raise KeyboardInterrupt
        return publish(path, raw)

    with monkeypatch.context() as patch:
        patch.setattr(ds, "_publish", fail_second)
        with pytest.raises(KeyboardInterrupt):
            ds.build_dataset(tmp_path, seeds=2)
    assert len(list(tmp_path.rglob("*.json.gz"))) == 1
    report = ds.build_dataset(tmp_path, seeds=2)
    assert report["created"] == report["reused"] == 1


def test_failed_atomic_publish_and_concurrent_duplicate(tmp_path, monkeypatch):
    path = tmp_path / "demo.json.gz"

    def failed_link(*_):
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(ds.os, "link", failed_link)
        with pytest.raises(OSError):
            ds._publish(path, b"first")
    assert not list(tmp_path.iterdir())
    assert ds._publish(path, b"first") and not ds._publish(path, b"second")
    assert gzip.decompress(path.read_bytes()) == b"first" and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("missing", [True, False])
def test_mortal_refuses_startup_and_mid_game_fallback(tmp_path, monkeypatch, missing):
    class Broken:
        def rank(self, _):
            raise RuntimeError("inference failed")

    def load():
        if missing:
            raise RuntimeError("missing weights")
        return Broken()

    monkeypatch.setattr(ds, "version", lambda _: "1.0")
    monkeypatch.setattr("quehun.coach.load_model", load)
    with pytest.raises(RuntimeError, match="降级"):
        ds.build_dataset(tmp_path, policy="mortal")
    assert not list(tmp_path.rglob("*.json.gz"))


@pytest.mark.model
@pytest.mark.slow
def test_verified_mortal_and_rules_never_split_the_same_wall(tmp_path, game_file):
    if not (model_dir() / POLICY.filename).is_file():
        pytest.skip("Requires verified local Mortal weights")
    path = tmp_path / "train" / game_file.name
    path.parent.mkdir()
    path.write_bytes(game_file.read_bytes())
    report = ds.build_dataset(tmp_path, policy="mortal")
    assert report["model_sha256"] == POLICY.sha256
    games = list(ds.iter_games(tmp_path, "train"))
    assert {g["meta"]["seed"] for g in games} == {0}
    assert [g["meta"]["policy"] for g in games] == ["mortal", "rules"]
    assert len(list(ds.iter_samples(tmp_path, "train", policy="mortal"))) == report["samples"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"first_seed": True},
        {"first_seed": -1},
        {"first_seed": 2**64 - 1, "seeds": 2},
        {"workers": 0},
        {"seeds": 0},
        {"policy": "auto"},
    ],
)
def test_reject_bad_arguments(tmp_path, kwargs):
    with pytest.raises(ValueError):
        ds.build_dataset(tmp_path, **kwargs)
    assert not list(tmp_path.iterdir())


def test_split_is_policy_independent_and_request_order_independent():
    assert [ds.split_for_seed(seed) for seed in (0, 3, 6)] == ["train", "test", "validation"]
    assert ds.split_for_seed(2**64 - 1) in ds.SPLITS
    for seed in (False, -1, 2**64):
        with pytest.raises(ValueError):
            ds.split_for_seed(seed)

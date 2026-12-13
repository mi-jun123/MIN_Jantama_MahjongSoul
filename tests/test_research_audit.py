"""Serial and pooled M5 audits, tamper detection and aggregate-only reports."""

import gzip
import hashlib
import json
import pickle
import runpy
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

from quehun.research import audit
from quehun.research import dataset as ds


def _write(root: Path, game: dict) -> Path:
    """Recompute a valid checksum even when the game has been deliberately altered."""
    meta = game["meta"]
    path = root / meta["split"] / f"{meta['policy']}-{meta['seed']:020d}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw, _ = ds._encoded(meta, game["samples"])
    path.write_bytes(gzip.compress(raw, mtime=0))
    return path


def _fake(seed: int, policy="rules", marker="E") -> dict:
    """Small structurally valid examples. Only the separate replay fixture runs a game."""
    versions = {"python": "3.11", "riichienv": "0.4.12"}
    if policy == "mortal":
        versions.update(mjai="0.2.1", numpy="2.4.6", onnxruntime="1.32.0")
    meta = {
        "version": ds.VERSION,
        "source": "quehun.Game",
        "game_mode": "4p-red-half",
        "rules": "GameRule.default_mjsoul",
        "policy": policy,
        "model_sha256": ds.POLICY.sha256 if policy == "mortal" else None,
        "code_sha256": "a" * 64,
        "versions": versions,
        "seed": seed,
        "split": ds.split_for_seed(seed),
        "decisions": [1] * 4,
    }
    hand = "1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 2p 3p 4p".split() + [marker]
    actions = [
        {"type": "dahai", "tile": t, "slot": i, "consumed": [], "tsumogiri": i == 13}
        for i, t in enumerate(hand)
    ]
    samples = []
    for seat in range(4):
        state = {
            "seat": seat,
            "seat_wind": "ESWN"[seat],
            "round_wind": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "remaining": 69,
            "indicators": ["C"],
            "scores": [25000] * 4,
            "rivers": [[], [], [], []],
            "melds": [[], [], [], []],
            "riichi": [False] * 4,
            "riichi_accepted": [False] * 4,
            "declaring": False,
            "last_discard": None,
            "hand": hand,
            "drawn": marker,
            "actions": actions,
        }
        label = {"action": 0, "rank": seat + 1, "score": 25000}
        samples.append({"input": state, "label": label})
    return {"meta": meta, "samples": samples}


def test_split_counts_and_digest_do_not_depend_on_path_or_listing_order(tmp_path):
    root, copy = tmp_path / "first", tmp_path / "second"
    paths = [
        _write(root, _fake(6, marker="S")),
        _write(root, _fake(0, "mortal")),
        _write(root, _fake(3, marker="N")),
        _write(root, _fake(0)),
    ]
    for path in reversed(paths):
        new = copy / path.relative_to(root)
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, new)
    report = audit.audit_dataset(root)
    assert audit.audit_dataset(copy) == report
    assert report["games"] == 4 and report["unique_seeds"] == 3
    assert report["samples"] == 16 and report["decisions_by_seat"] == [4] * 4
    assert report["windows"] == {"draw": 16}
    assert report["splits"]["train"]["unique_seeds"] == 1
    assert report["splits"]["train"]["games"] == 2
    assert report["splits"]["test"]["policies"]["mortal"]["games"] == 0
    assert report["splits"]["validation"]["policies"]["rules"]["samples"] == 4
    assert report["policies"]["rules"]["games"] == 3
    # No contribution from validation or test. All 14 discards count as one offer.
    for policy in ("rules", "mortal"):
        assert report["training_coverage"][policy] == {
            "decisions_by_offer": {"dahai": 4},
            "games_by_offer": {"dahai": 1},
            "discard_choices_by_riichi_opponents": [4, 0, 0, 0],
        }
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.name):
        digest.update(bytes.fromhex(ds.load_game(path)["sha256"]))
    assert report["sha256"] == digest.hexdigest()
    text = json.dumps(report)
    for token in ('"input"', '"label"', '"rank"', '"score"', '"seed"', '"actions"', "1m", ".gz"):
        assert token not in text


def test_training_offers_do_not_count_duplicates_or_actual_choices():
    group = audit._TrainCoverage()
    discards = [{"type": "dahai", "tile": tile} for tile in ("5m", "5m", "5mr")]
    declared = [False, True, True, False]
    group.add(
        [
            {
                "actions": [{"type": "chi"}, {"type": "chi"}, {"type": "pon"}, {"type": "none"}],
                "riichi": declared,
            },
            {"actions": discards, "riichi": declared},
            {"actions": discards[:2], "riichi": declared},
        ]
    )
    report = group.report()
    assert report["decisions_by_offer"] == {"chi": 1, "pon": 1, "none": 1, "dahai": 2}
    assert report["games_by_offer"]["dahai"] == 1
    assert report["discard_choices_by_riichi_opponents"] == [0, 0, 1, 0]


class _FakePool:
    """Finish tasks in reverse order, then yield in the original order."""

    def __init__(self):
        self.reports = []
        self.checks = 0

    def checkpoint(self):
        self.checks += 1

    def progress(self, done, total):
        self.reports.append((done, total))

    def map(self, fn, tasks):
        completed = []
        for task in reversed(list(tasks)):
            number, path, replay = task
            assert isinstance(number, int) and isinstance(path, Path) and isinstance(replay, bool)
            result = pickle.loads(pickle.dumps(fn(task, None)))
            assert (result.coverage is not None) == (path.parent.name == "train")
            assert not {"samples", "input", "label", "hand", "actions"} & result.meta.keys()
            completed.append(result)
        yield from reversed(completed)


def test_parallel_reports_are_identical_and_coverage_is_merged(tmp_path):
    another = next(seed for seed in range(1, 100) if ds.split_for_seed(seed) == "train")
    for game in (_fake(0), _fake(0, "mortal"), _fake(3, marker="S"), _fake(another, marker="N")):
        _write(tmp_path, game)
    pool = _FakePool()
    serial = audit.audit_dataset(tmp_path)
    parallel = audit.audit_dataset(tmp_path, pool=pool)
    assert json.dumps(parallel) == json.dumps(serial)
    assert parallel["training_coverage"]["rules"] == {
        "decisions_by_offer": {"dahai": 8},
        "games_by_offer": {"dahai": 2},
        "discard_choices_by_riichi_opponents": [8, 0, 0, 0],
    }
    assert pool.checks >= 4 and pool.reports == [(i, 4) for i in range(1, 5)]
    with pytest.raises(ValueError, match="同时"):
        audit.audit_dataset(tmp_path, pool=pool, pace=pool)


def test_copy_with_new_seed_and_changed_labels_still_fails(tmp_path):
    _write(tmp_path, _fake(0))
    copied = _fake(3)
    copied["samples"][0]["label"]["action"] = 7
    _write(tmp_path, copied)
    with pytest.raises(ValueError, match="重复"):
        audit.audit_dataset(tmp_path)


@pytest.mark.parametrize("mismatch", ["code", "runtime", "across_policy"])
def test_provenance_mismatch_across_partitions(tmp_path, mismatch):
    _write(tmp_path, _fake(0))
    other = _fake(6, "mortal" if mismatch == "across_policy" else "rules", "P")
    if mismatch == "code":
        other["meta"]["code_sha256"] = "f" * 64
    else:
        other["meta"]["versions"]["riichienv"] = "9.0"
    _write(tmp_path, other)
    with pytest.raises(ValueError, match="版本"):
        audit.audit_dataset(tmp_path)


@pytest.mark.parametrize(
    "fault", ["empty", "orphan", "damaged", "misplaced", "extra", "subdir", "label"]
)
def test_file_or_input_error_aborts_the_entire_audit(tmp_path, fault):
    if fault != "empty":
        path = _write(tmp_path, _fake(0))
        if fault == "orphan":
            (path.parent / ".game-broken.tmp").write_bytes(b"unfinished")
        elif fault == "damaged":
            path.write_bytes(b"invalid gzip")
        elif fault == "misplaced":
            (tmp_path / "test").mkdir()
            path.rename(tmp_path / "test" / path.name)
        elif fault == "extra":
            (tmp_path / "unknown").mkdir()
        elif fault == "subdir":
            (path.parent / "nested").mkdir()
        else:
            invalid = _fake(0)
            invalid["samples"][2]["label"]["action"] = 14
            _write(tmp_path, invalid)
    with pytest.raises(ValueError):
        audit.audit_dataset(tmp_path)


def test_change_during_audit_is_detected(tmp_path, monkeypatch):
    _write(tmp_path, _fake(0))
    load_game = ds.load_game

    def concurrent_write(path):
        result = load_game(path)
        _write(tmp_path, _fake(3, marker="F"))
        return result

    monkeypatch.setattr(ds, "load_game", concurrent_write)
    with pytest.raises(ValueError, match="变化"):
        audit.audit_dataset(tmp_path)


@pytest.fixture(scope="module")
def actual_file(tmp_path_factory):
    root = tmp_path_factory.mktemp("actual")
    ds.build_dataset(root, first_seed=3)
    return next(root.glob("test/*.json.gz"))


def test_replay_does_not_call_policy_and_obeys_low_impact_checkpoints(actual_file, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not run a policy")

    class Pace:
        calls = 0
        reports = []

        def checkpoint(self):
            self.calls += 1

        def progress(self, done, total):
            self.reports.append((done, total))

    monkeypatch.setattr(ds, "Coach", forbidden)
    monkeypatch.setattr("quehun.coach.load_model", forbidden)
    pace = Pace()
    result = audit.audit_dataset(actual_file.parents[1], replay=True, pace=pace)
    assert pace.calls >= result["samples"] + 2
    assert pace.reports == [(1, 1)]
    assert result["replay"] and result["splits"]["test"]["games"] == 1
    assert result["sha256"] == audit.audit_dataset(actual_file.parents[1])["sha256"]


@pytest.mark.parametrize("fault", ["projection", "choice", "outcome", "missing", "additional"])
def test_replay_detects_rehashed_semantic_errors(tmp_path, actual_file, fault):
    game = ds.load_game(actual_file)
    rows = game["samples"]
    if fault == "projection":
        rows[0]["input"]["remaining"] = 0
    elif fault == "choice":
        row = rows[0]
        moves = row["input"]["actions"]
        original = moves[row["label"]["action"]]
        row["label"]["action"] = next(i for i, a in enumerate(moves) if a["tile"] != original["tile"])
    elif fault == "outcome":
        for row in rows:
            seat = row["input"]["seat"]
            row["label"].update(rank=seat + 1, score=25000)
    else:
        seat = rows[-1]["input"]["seat"]
        adjustment = 1 if fault == "additional" else -1
        game["meta"]["decisions"][seat] += adjustment
        if adjustment == 1:
            rows.append(rows[-1])
        else:
            rows.pop()
    _write(tmp_path, game)
    assert audit.audit_dataset(tmp_path)["games"] == 1
    with pytest.raises(ValueError, match="重放"):
        audit.audit_dataset(tmp_path, replay=True)


@pytest.fixture
def command(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_dataset.py"
    return runpy.run_path(str(path))["main"]


def test_cli_pool_forwards_limits_and_does_not_publish_failed_replay(tmp_path, command, monkeypatch):
    root, output, stop = tmp_path / "data", tmp_path / "result.json", tmp_path / "pause"
    _write(root, _fake(0))
    pool = _FakePool()

    def make_pool(ids, *, core_percent, stop_file):
        assert ids == [0, 2, 4, 6] and core_percent == 42 and stop_file == stop
        return nullcontext(pool)

    monkeypatch.setitem(command.__globals__, "LocalPool", make_pool)
    args = ["--root", str(root), "--cpu-ids", "0", "2", "4", "6", "--output", str(output)]
    with pytest.raises(SystemExit) as failure:
        command(args)
    assert failure.value.code == 2 and not output.exists()
    args.extend(["--low-impact", "--core-percent", "42", "--stop-file", str(stop)])
    with pytest.raises(SystemExit) as failure:
        command([*args, "--replay"])
    assert failure.value.code == 2 and not output.exists()
    command(args)
    assert pool.reports == [(1, 1)]
    assert json.loads(output.read_bytes()) == audit.audit_dataset(root)


def test_cli_output_is_independent_and_never_clobbers(tmp_path, command, capsys):
    root = tmp_path / "source"
    path = _write(root, _fake(3))
    before = path.read_bytes()
    report = tmp_path / "reports" / "aggregate.json"
    command(["--root", str(root), "--output", str(report)])
    assert json.loads(capsys.readouterr().out) == json.loads(report.read_text(encoding="utf-8"))
    report.write_bytes(b"keep me")
    for target in (report, root / "inside.json", tmp_path / "other.txt"):
        with pytest.raises(SystemExit) as failure:
            command(["--root", str(root), "--output", str(target)])
        assert failure.value.code == 2
    assert report.read_bytes() == b"keep me" and path.read_bytes() == before
    assert not (root / "inside.json").exists()


def test_expected_build_requires_full_coverage_and_never_publishes_on_mismatch(
    tmp_path, command, capsys, actual_file
):
    root = actual_file.parents[1]
    run = ds.build_dataset(root, first_seed=3)
    path = tmp_path / "build.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    args = ["--root", str(root), "--expect-run", str(path)]
    command(args)
    result = json.loads(capsys.readouterr().out)
    assert result["matched_runs"] and not result["replay"]
    assert audit.audit_dataset(root, pool=_FakePool(), expected_runs=[run]) == result
    assert result["sources"]["rules"]["code_sha256"] == run["code_sha256"]
    assert result["policies"]["rules"]["sha256"] == run["sha256"]
    assert not audit.audit_dataset(root)["matched_runs"]
    report = tmp_path / "result.json"
    args.extend(["--output", str(report)])
    for mutation in [
        {"sha256": "a" * 64},
        {"code_sha256": "b" * 64},
        {"first_seed": 0},
        {"games": True},
        {"created": 2, "reused": -1},
        {"samples": run["samples"] - 1},
        {"splits": {}},
        {"policy": "mortal"},
    ]:
        path.write_text(json.dumps({**run, **mutation}), encoding="utf-8")
        with pytest.raises(SystemExit) as failure:
            command(args)
        assert failure.value.code == 2 and not report.exists()
    with pytest.raises(ValueError, match="重复"):
        audit.audit_dataset(root, pool=_FakePool(), expected_runs=[run, run])


def test_missing_or_extra_games_cannot_pass_a_completed_build_check(tmp_path):
    run = ds.build_dataset(tmp_path, first_seed=0, seeds=3)
    assert audit.audit_dataset(tmp_path, expected_runs=[run])["games"] == 3
    middle = next(tmp_path.glob("*/rules-*01.json.gz"))
    original = middle.read_bytes()
    middle.unlink()
    # The remaining two files are internally consistent. The expected range isn't.
    assert audit.audit_dataset(tmp_path)["games"] == 2
    with pytest.raises(ValueError, match="不连续"):
        audit.audit_dataset(tmp_path, expected_runs=[run])
    middle.write_bytes(original)
    other = _fake(1, "mortal")
    other["meta"]["versions"].update(run["versions"])
    _write(tmp_path, other)
    with pytest.raises(ValueError, match="全部策略"):
        audit.audit_dataset(tmp_path, expected_runs=[run])


def test_cli_stop_does_not_publish_partial_statistics(tmp_path, command):
    root = tmp_path / "source"
    _write(root, _fake(0))
    report, stop = tmp_path / "summary.json", tmp_path / "stop"
    stop.touch()
    args = ["--root", str(root), "--output", str(report), "--stop-file", str(stop)]
    with pytest.raises(SystemExit) as failure:
        command(args)
    assert failure.value.code == 2
    pytest.importorskip("psutil")
    with pytest.raises(SystemExit) as interrupted:
        command([*args, "--low-impact"])
    assert interrupted.value.code == 130 and not report.exists()

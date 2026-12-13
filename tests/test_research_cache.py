"""Feature caches are local, source-bound and safe to interrupt between games."""

import gzip
import hashlib
import json
import runpy
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import pytest

from quehun.research import audit, dataset

np = pytest.importorskip("numpy")
cache = pytest.importorskip("quehun.research.cache")


@pytest.fixture(scope="module")
def verified(tmp_path_factory):
    root = tmp_path_factory.mktemp("source")
    build = dataset.build_dataset(root)
    report = audit.audit_dataset(root, expected_runs=[build], replay=True)
    return root, report, next(dataset.iter_games(root, "train", policy="rules"))


def _write_short(root, original, seed=0):
    """Keep one decision per seat for file format tests without playing more games."""
    split = dataset.split_for_seed(seed)
    meta = dict(original["meta"], seed=seed, split=split, decisions=[1] * 4)
    rows = [next(row for row in original["samples"] if row["input"]["seat"] == i) for i in range(4)]
    path = root / split / f"rules-{seed:020d}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(dataset._encoded(meta, rows)[0], mtime=0))
    return path


@pytest.fixture
def short(tmp_path, verified):
    root = tmp_path / "source"
    _write_short(root, verified[2])
    return dict(root=root, cache_dir=tmp_path / "cache", policy="rules", split="train")


def test_full_game_legal_order_targets_and_resume_without_encoding(verified, tmp_path, monkeypatch):
    root, report, game = verified
    opts = dict(root=root, cache_dir=tmp_path / "cache", policy="rules", split="train")
    result = cache.build_cache(**opts, audit=report)
    assert result["created"] == result["games"] == 1 and result["matched_audit"]
    assert result["source_sha256"] == report["splits"]["train"]["policies"]["rules"]["sha256"]
    (data,) = cache.iter_cached_games(**opts)
    assert data.states.shape == (result["samples"], 640)
    assert data.actions.shape == (result["actions"], 128)
    assert data.offsets[0] == 0 and data.offsets[-1] == result["actions"]
    assert len(set(np.diff(data.offsets))) > 1
    assert not any(a.flags.writeable for a in data)
    for idx, row in enumerate(game["samples"]):
        start, end = data.offsets[idx : idx + 2]
        assert end - start == len(row["input"]["actions"])
        assert data.choice[idx] == row["label"]["action"]
        assert data.rank[idx] == row["label"]["rank"] and data.score[idx] == row["label"]["score"]
        if idx % 51 == 0:
            states, actions = cache.features.encode(row["input"])
            np.testing.assert_array_equal(data.states[idx], states)
            np.testing.assert_array_equal(data.actions[start:end], actions)
    monkeypatch.setattr(cache.features, "encode", lambda _: pytest.fail("Unexpected encoding"))
    reused = cache.build_cache(**opts, audit=report)
    assert reused["created"] == 0 and reused["reused"] == 1
    assert reused["sha256"] == result["sha256"]


@pytest.mark.parametrize("fault", ["missing", "version", "replay", "partial", "count", "hash", "source"])
def test_bad_audit_fails_before_writing_any_cache(verified, tmp_path, fault):
    root, original, _ = verified
    report = deepcopy(original)
    group = report["splits"]["train"]["policies"]["rules"]
    if fault == "missing":
        del report["sources"]
    elif fault == "version":
        report["audit_version"] = True
    elif fault == "replay":
        report["replay"] = False
    elif fault == "partial":
        report["matched_runs"] = False
    elif fault == "count":
        group["samples"] += 1
    elif fault == "hash":
        group["sha256"] = "0" * 64
    else:
        report["sources"]["rules"]["rules"] = "other"
    target = tmp_path / "cache"
    with pytest.raises(ValueError, match="审计"):
        cache.build_cache(root, split="train", policy="rules", cache_dir=target, audit=report)
    assert not target.exists()


@pytest.mark.parametrize(
    "fault", ["bad_zip", "dtype", "shape", "nan", "range", "hash", "offset", "rank"]
)
def test_damaged_cache_never_silently_repaired(short, fault):
    cache.build_cache(**short)
    (path,) = short["cache_dir"].glob("*/*.npz")
    if fault == "bad_zip":
        path.write_bytes(b"broken")
    else:
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        if fault == "dtype":
            arrays["choice"] = arrays["choice"].astype(np.float32)
        elif fault == "shape":
            arrays["actions"] = arrays["actions"][:-1]
        elif fault == "nan":
            arrays["states"][0, 0] = np.nan
        elif fault == "range":
            arrays["actions"][0, 1] = 2
        elif fault == "hash":
            arrays["states"][0, 1] = -0.125
        else:
            arrays["offsets" if fault == "offset" else "rank"][0] = 42
            del arrays["sha256"]
            arrays["sha256"] = np.frombuffer(cache._digest(arrays), dtype="u1")
        np.savez_compressed(path, **arrays)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        next(cache.iter_cached_games(**short))
    with pytest.raises(ValueError):
        cache.build_cache(**short)
    assert path.read_bytes() == before


def test_changed_source_or_version_needs_a_new_cache(short, verified, monkeypatch):
    cache.build_cache(**short)
    for version in ("new", "visible-v2"):
        with monkeypatch.context() as patch:
            patch.setattr(cache.features, "FEATURE_VERSION", version)
            with pytest.raises(ValueError, match="版本"):
                cache.build_cache(**short)
    changed = deepcopy(verified[2])
    changed["meta"]["code_sha256"] = "e" * 64
    _write_short(short["root"], changed)
    with pytest.raises(ValueError, match="来源"):
        cache.build_cache(**short)


def test_only_explicit_non_test_partition_and_independent_destination(short, verified):
    root = short["root"]
    _write_short(root, verified[2], seed=6)
    _write_short(root, verified[2], seed=3).write_bytes(b"no access")
    for change in (
        {"split": "test"},
        {"policy": None},
        {"policy": "mortal"},
        {"cache_dir": root / "bad"},
        {"cache_dir": root.parent},
    ):
        with pytest.raises(ValueError):
            cache.build_cache(**{**short, **change})
    assert not short["cache_dir"].exists()
    result = cache.build_cache(**{**short, "split": "validation"})
    assert result["games"] == 1 and result["split"] == "validation"
    assert [path.name for path in short["cache_dir"].iterdir()] == ["validation"]


def test_interrupted_build_resumes_in_order_and_matches_uninterrupted(short, verified, tmp_path):
    _write_short(short["root"], verified[2], seed=1)

    class Stop:
        def checkpoint(self):
            pass

        def progress(self, number, total, created):
            assert number == created == 1 and total == 2
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cache.build_cache(**short, pace=Stop())
    (first,) = short["cache_dir"].glob("*/*.npz")
    assert first.name == f"rules-{0:020d}.npz"
    resumed = cache.build_cache(**short)
    fresh = cache.build_cache(**{**short, "cache_dir": tmp_path / "control"})
    assert resumed["created"] == resumed["reused"] == 1
    assert resumed["sha256"] == fresh["sha256"] and resumed["source_sha256"] == fresh["source_sha256"]


def test_failed_publish_never_leaves_a_partial_file(short, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cache.os, "link", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cache.build_cache(**short)
    assert not list((short["cache_dir"] / "train").iterdir())


class ReversePool:
    """Complete files out of order, then yield in submission order like LocalPool."""

    def __init__(self):
        self.batches = []
        self.progress_log = []

    def checkpoint(self):
        pass

    def progress(self, number, total, created=None):
        self.progress_log.append((number, total, created))

    def map(self, fn, tasks):
        tasks = list(tasks)
        assert "<locals>" not in fn.__qualname__
        for task in tasks:
            fields = task if isinstance(task, tuple) else (task,)
            assert all(v is None or isinstance(v, (Path, str, bytes)) for v in fields)
        self.batches.append(len(tasks))
        done = [fn(task, None) for task in reversed(tasks)]
        yield from reversed(done)


def test_parallel_preflight_and_build_match_ordered_serial_resume(short, verified):
    _write_short(short["root"], verified[2], seed=1)
    report = deepcopy(verified[1])
    group = report["splits"]["train"]["policies"]["rules"]
    digest = hashlib.sha256()
    for game in dataset.iter_games(short["root"], "train", policy="rules"):
        digest.update(bytes.fromhex(game["sha256"]))
    group.update(games=2, samples=8, sha256="0" * 64)
    pool = ReversePool()
    with pytest.raises(ValueError, match="审计"):
        cache.build_cache(**short, audit=report, pool=pool)
    assert not short["cache_dir"].exists() and pool.batches == [2]
    group["sha256"] = digest.hexdigest()
    pool = ReversePool()
    first = cache.build_cache(**short, audit=report, pool=pool)
    assert pool.batches == [2, 2] and first["created"] == 2
    assert pool.progress_log == [(1, 2, None), (2, 2, None), (1, 2, 1), (2, 2, 2)]
    serial = cache.build_cache(**short, audit=report)
    assert serial["reused"] == 2 and serial["sha256"] == first["sha256"]
    assert cache.build_cache(**short, audit=report, pool=pool) == serial


def test_parallel_rejects_mixed_provenance_without_report(short, verified):
    changed = deepcopy(verified[2])
    changed["meta"]["code_sha256"] = "e" * 64
    _write_short(short["root"], changed, seed=1)
    with pytest.raises(ValueError, match="同时"):
        cache.build_cache(**short, pace=ReversePool(), pool=ReversePool())
    with pytest.raises(ValueError, match="版本"):
        cache.build_cache(**short, pool=ReversePool())
    assert not short["cache_dir"].exists()


def test_cli_explicit_selection_pacing_and_stop(short, monkeypatch, capsys):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    command = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "cache_features.py"))[
        "main"
    ]
    base = ["--root", str(short["root"]), "--cache-dir", str(short["cache_dir"])]
    for extra in ([], ["--split", "train"], ["--policy", "rules", "--split", "test"]):
        with pytest.raises(SystemExit) as failure:
            command([*base, *extra])
        assert failure.value.code == 2
    stop = short["root"].parent / "stop"

    def limiter(*, cpu_id, core_percent, stop_file):
        assert cpu_id == 3 and core_percent == 84 and stop_file == stop
        if stop.exists():
            raise KeyboardInterrupt

    monkeypatch.setitem(command.__globals__, "LowImpact", limiter)
    args = [*base, "--split", "train", "--policy", "rules", "--cpu-id", "3", "--core-percent", "84"]
    stop.touch()
    with pytest.raises(SystemExit) as interrupted:
        command([*args, "--stop-file", str(stop)])
    assert interrupted.value.code == 130 and not short["cache_dir"].exists()
    stop.unlink()
    command([*args, "--stop-file", str(stop)])
    assert json.loads(capsys.readouterr().out)["created"] == 1

    def launch(ids, *, core_percent, stop_file):
        assert ids == [0, 2, 4, 6] and core_percent == 75 and stop_file == stop
        return nullcontext(ReversePool())

    monkeypatch.setitem(command.__globals__, "LocalPool", launch)
    with pytest.raises(SystemExit) as conflict:
        command([*args, "--cpu-ids", "0", "2"])
    assert conflict.value.code == 2
    args = [*base, "--split", "train", "--policy", "rules", "--stop-file", str(stop)]
    command([*args, "--core-percent", "75", "--cpu-ids", "0", "2", "4", "6"])
    assert json.loads(capsys.readouterr().out)["reused"] == 1

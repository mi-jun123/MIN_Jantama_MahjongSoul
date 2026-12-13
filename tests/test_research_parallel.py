"""End-to-end checks for bounded, CPU-pinned M5 workers."""

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from quehun.research import audit, dataset, parallel
from quehun.research.parallel import LocalPool, ordered

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def two_cpus():
    process = pytest.importorskip("psutil").Process()
    if not hasattr(process, "cpu_affinity") or len(allowed := process.cpu_affinity()) < 2:
        pytest.skip("requires two allowed logical CPUs")
    return list(map(str, allowed[:2]))


def test_cannot_mix_limits_and_stop_prevents_startup(tmp_path):
    stop = tmp_path / "stop"
    stop.touch()
    with pytest.raises(KeyboardInterrupt), LocalPool([0, 1], stop_file=stop):
        pytest.fail("no worker should be created")
    with pytest.raises(ValueError):
        LocalPool([0])
    with pytest.raises(ValueError):
        list(ordered(None, [], pace=object(), pool=object()))
    with pytest.raises(RuntimeError):
        list(LocalPool([0, 1]).map(None, []))
    with pytest.raises(ValueError):
        dataset.build_dataset(tmp_path / "new", workers=2, pool=object())
    assert not (tmp_path / "new").exists()


def test_parent_observes_stop_while_waiting_and_cancels_queued_work(tmp_path, monkeypatch):
    stop, event = tmp_path / "stop", threading.Event()
    pool = LocalPool([0, 1], stop_file=stop)
    pending = []

    def submit(*args):
        pending.append(Future())
        return pending[-1]

    def request_stop(futures, timeout):
        assert list(futures) == pending[:1] and 0 < timeout <= 0.5
        stop.touch()

    pool._executor = SimpleNamespace(submit=submit)
    pool._cancelled = event
    monkeypatch.setattr(parallel, "wait", request_stop)
    with pytest.raises(KeyboardInterrupt):
        list(pool.map(None, range(100)))
    assert event.is_set() and len(pending) == 4 and all(f.cancelled() for f in pending)


@pytest.mark.parametrize(
    "args",
    [
        ["--cpu-ids", "0", "1"],
        ["--low-impact", "--cpu-id", "0", "--cpu-ids", "0", "1"],
        ["--low-impact", "--cpu-ids", "0", "1", "--workers", "2"],
        ["--low-impact", "--cpu-ids", "0", "0"],
    ],
)
def test_invalid_parallel_options_never_start_a_game(tmp_path, args):
    root = tmp_path / "source"
    result = subprocess.run(
        [sys.executable, str(_SCRIPTS / "build_dataset.py"), "--root", str(root), *args],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 2 and not result.stdout and not root.exists()


def test_stop_after_publish_cancels_both_workers_and_leaves_resumable_games(tmp_path, two_cpus):
    stop, root = tmp_path / "stop", tmp_path / "games"
    done = threading.Event()

    def stop_after_first_game():
        while not done.wait(0.05):
            if any(root.glob("*/*.json.gz")):
                stop.touch()
                return

    watcher = threading.Thread(target=stop_after_first_game, daemon=True)
    watcher.start()
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(_SCRIPTS / "build_dataset.py"),
                "--root",
                str(root),
                "--low-impact",
                "--cpu-ids",
                *two_cpus,
                "--core-percent",
                "84",
                "--seeds",
                "6",
                "--stop-file",
                str(stop),
            ],
            capture_output=True,
            timeout=60,
        )
    finally:
        done.set()
        watcher.join(timeout=2)
    assert result.returncode == 130 and not result.stdout
    files = list(root.glob("*/*.json.gz"))
    assert 0 < len(files) < 6 and not list(root.rglob("*.tmp"))
    assert audit.audit_dataset(root, replay=True)["games"] == len(files)
    resumed = dataset.build_dataset(root, seeds=6)
    assert resumed["reused"] == len(files)
    assert audit.audit_dataset(root, expected_runs=[resumed])["matched_runs"]


def test_parallel_cli_matches_serial_from_sampling_to_cached_arrays(tmp_path, two_cpus):
    psutil = pytest.importorskip("psutil")
    pytest.importorskip("numpy")
    from quehun.research.cache import build_cache

    process = psutil.Process()
    allowed = process.cpu_affinity()
    parallel = ["--cpu-ids", *two_cpus, "--core-percent", "84"]
    root = tmp_path / "source"
    expected = tmp_path / "expected.json"
    verified = tmp_path / "verified.json"
    output = tmp_path / "cache"

    def invoke(script, *args):
        result = subprocess.run(
            [sys.executable, str(_SCRIPTS / (script + ".py")), "--root", str(root), *parallel, *args],
            capture_output=True,
            timeout=120,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
        return json.loads(result.stdout)

    build = invoke("build_dataset", "--low-impact", "--seeds", "2")
    assert build["created"] == 2 and build["reused"] == 0
    serial = dataset.build_dataset(tmp_path / "serial", seeds=2)
    assert serial["created"] == 2 and serial == build
    expected.write_text(json.dumps(build), encoding="utf-8")
    report = invoke(
        "audit_dataset",
        "--low-impact",
        "--replay",
        "--expect-run",
        str(expected),
        "--output",
        str(verified),
    )
    assert report == json.loads(verified.read_bytes())
    assert report == audit.audit_dataset(root, replay=True, expected_runs=[build])
    result = invoke(
        "cache_features",
        "--policy",
        "rules",
        "--split",
        "train",
        "--audit",
        str(verified),
        "--cache-dir",
        str(output),
    )
    assert result["games"] == result["created"] == 2 and result["matched_audit"]
    opts = dict(root=root, policy="rules", split="train", audit=report)
    assert build_cache(**opts, cache_dir=tmp_path / "control") == result
    reuse = build_cache(**opts, cache_dir=output)
    assert reuse == {**result, "created": 0, "reused": 2}
    assert process.cpu_affinity() == allowed

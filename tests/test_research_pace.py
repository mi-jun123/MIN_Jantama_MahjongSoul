"""Offline M5 pacing must be local, interruptible, and preserve saved games."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from quehun.research import dataset, pace


class Clock:
    def __init__(self):
        self.cpu = self.wall = 0.0
        self.sleeps = []

    def process_time(self):
        return self.cpu

    def monotonic(self):
        return self.wall

    def run(self, seconds, waiting=0.0):
        self.cpu += seconds
        self.wall += seconds + waiting

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.wall += seconds


class Process:
    def __init__(self):
        self.allowed = [3, 7, 9]
        self.priority = None

    def cpu_affinity(self, cpus=None):
        if cpus is not None:
            assert set(cpus) <= set(self.allowed)
            self.allowed = cpus
        return self.allowed

    def nice(self, value=None):
        if value is not None:
            self.priority = value
        return self.priority


@pytest.fixture
def fake(monkeypatch):
    process, clock, load = Process(), Clock(), [0]
    psutil = SimpleNamespace(
        Process=lambda: process,
        cpu_count=lambda: 24,
        cpu_percent=lambda: load.pop(0) if load else 0,
        IDLE_PRIORITY_CLASS=64,
        Error=RuntimeError,
    )
    monkeypatch.setattr(pace, "time", clock)
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, "8")
    return process, clock, load


def test_gentle_default_uses_one_allowed_processor_and_never_earns_idle_credit(fake):
    process, clock, _ = fake
    limiter = pace.LowImpact()
    assert process.allowed == [3] and process.priority == (64 if os.name == "nt" else 19)
    assert os.environ["MKL_NUM_THREADS"] == os.environ["OPENBLAS_NUM_THREADS"] == "1"
    clock.run(0.12)
    limiter.checkpoint()
    assert clock.wall == pytest.approx(1.0)
    assert "0.50%" in limiter.status()
    clock.run(0.06, waiting=4)
    limiter.checkpoint()
    assert clock.wall == pytest.approx(5.06)
    clock.run(0.12)
    limiter.checkpoint()
    assert clock.wall == pytest.approx(6.06)
    limiter.checkpoint(rest=True)
    assert clock.wall == pytest.approx(8.06)
    assert 0 < max(clock.sleeps) <= 0.5


def test_configurable_fraction_and_busy_machine_pause_with_hysteresis(fake):
    _, clock, load = fake
    limiter = pace.LowImpact(core_percent=10)
    load.extend([61, 59, 45, 44])
    clock.run(0.25)
    limiter.checkpoint()
    assert clock.wall == pytest.approx(8.5)
    assert limiter.busy_wait == pytest.approx(6)
    assert not load


def test_explicit_processor_for_separate_ranges_is_still_single_core(fake):
    process, _, _ = fake
    limiter = pace.LowImpact(cpu_id=7, core_percent=84)
    assert process.allowed == [7] and limiter.core == 7
    assert "CPU 7 / 24" in limiter.status()


@pytest.mark.parametrize("cpu_id", [2, -1, False, 7.0, "7"])
def test_never_widen_the_inherited_affinity(fake, cpu_id):
    with pytest.raises(ValueError, match="允许范围"):
        pace.LowImpact(cpu_id=cpu_id)
    assert fake[0].allowed == [3, 7, 9] and fake[0].priority is None


@pytest.mark.parametrize("percent", [48, 84, 90])
def test_higher_budget_stays_on_one_core_and_preserves_rest(fake, percent):
    process, clock, _ = fake
    limiter = pace.LowImpact(core_percent=percent)
    clock.run(percent / 100)
    limiter.checkpoint()
    assert clock.wall == pytest.approx(1.0)
    assert process.allowed == [3] and f"{percent / 24:.2f}%" in limiter.status()
    limiter.checkpoint(rest=True)
    assert clock.wall == pytest.approx(3.0)


@pytest.mark.parametrize("bad", [0, 91, -1, True, 0.25, None])
def test_no_unbounded_mode_on_invalid_budget(fake, bad):
    with pytest.raises(ValueError):
        pace.LowImpact(core_percent=bad)
    assert fake[0].priority is None


def test_refuse_an_unenforceable_limit(fake, monkeypatch):
    process, _, _ = fake
    monkeypatch.setattr(process, "cpu_affinity", lambda cpus=None: [0, 1])
    with pytest.raises(RuntimeError, match="单核"):
        pace.LowImpact()


def test_low_impact_rejects_worker_pool_before_starting(tmp_path, fake):
    with pytest.raises(ValueError, match="单进程"):
        dataset.build_dataset(tmp_path, workers=2, pace=pace.LowImpact())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("busy", [True, False])
def test_stop_is_observed_during_cooldown_and_busy_pause(fake, tmp_path, monkeypatch, busy):
    _, clock, load = fake
    flag = tmp_path / "stop"
    limiter = pace.LowImpact(stop_file=flag)
    if busy:
        load.extend([100] * 20)
        clock.run(0.04, waiting=3)
    else:
        clock.run(0.9)
    sleep = clock.sleep

    def request_stop(seconds):
        sleep(seconds)
        flag.touch()

    monkeypatch.setattr(clock, "sleep", request_stop)
    with pytest.raises(KeyboardInterrupt):
        limiter.checkpoint()
    assert clock.sleeps == [0.5]


def test_stop_file_prevents_any_work(tmp_path):
    pytest.importorskip("psutil")
    path = tmp_path / "paused"
    path.touch()
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_dataset.py"
    cmd = [
        sys.executable,
        str(script),
        "--low-impact",
        "--stop-file",
        str(path),
        "--root",
        str(tmp_path),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    assert result.returncode == 130 and not result.stdout
    assert list(tmp_path.iterdir()) == [path]


def test_progress_and_resume_leave_data_unchanged(fake, tmp_path, capsys):
    _, clock, _ = fake
    limiter = pace.LowImpact()
    report = dataset.build_dataset(tmp_path, seeds=2, pace=limiter)
    assert clock.wall == 2.0 and "[2/2]" in capsys.readouterr().err
    assert report["created"] == 2
    resume = dataset.build_dataset(tmp_path, seeds=2, pace=limiter)
    assert clock.wall == 2.0  # No inter-match rest on a verified existing game.
    assert resume["reused"] == 2 and resume["sha256"] == report["sha256"]
    assert dataset.build_dataset(tmp_path / "control", seeds=2)["sha256"] == report["sha256"]

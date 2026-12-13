"""The review tool is read-only and requires explicit opt-in to a data source."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_pilot.py"


def call(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(SCRIPT), *args],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=90,
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--check", "examples", "--root", "."],
        ["--check", "records"],
        ["--check", "timing", "--root", ".", "--policies", "mortal"],
        ["--cpu-ids", "0", "1"],
        ["--check", "branches", "--root", ".", "--preview", "4", "--limit", "2"],
        ["--check", "branches", "--root", ".", "--limit", "0"],
    ],
)
def test_incompatible_arguments_fail_without_creating_files(tmp_path, args):
    result = call(tmp_path, *args)
    assert result.returncode == 2 and not result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [[], ["--check", "branches", "--root", ".", "--cpu-ids", "0", "1"]])
def test_stop_flag_prevents_both_parallel_and_serial_startup(tmp_path, args):
    stop = tmp_path / "pause"
    stop.touch()
    result = call(tmp_path, "--stop-file", str(stop), *args)
    assert result.returncode == 130 and not result.stdout
    assert list(tmp_path.iterdir()) == [stop]


def test_default_runs_synthetic_checks_without_files(tmp_path):
    pytest.importorskip("torch")
    psutil = pytest.importorskip("psutil")
    if not hasattr(psutil.Process(), "cpu_affinity"):
        pytest.skip("low-priority review requires CPU affinity")
    result = call(tmp_path, "--core-percent", "84")
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["check"] == "examples" and out["training"] is False
    assert out["synthetic_outcomes"]["identical_loss"]
    assert out["control"]["state_outcomes_invariant"]
    assert "records" not in out and not list(tmp_path.iterdir())

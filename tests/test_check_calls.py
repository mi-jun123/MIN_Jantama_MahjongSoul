"""Smoke and failure checks for the local post-call verifier."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_calls  # noqa: E402


def test_seeded_sample_and_step_limit():
    report = check_calls.benchmark(first_seed=0, seeds=2)
    assert report["calls"] == 26
    assert (report["chi"], report["pon"], report["candidates"]) == (14, 12, 78)
    assert (report["multiple"], report["red"]) == (11, 2)
    assert check_calls.benchmark(first_seed=1, seeds=1, steps=1)["calls"] == 0


def test_wrong_unseen_count_reports_reproducible_location(monkeypatch):
    analyze = check_calls.analyze_hand

    def broken(hand, *, previous, context):
        result = analyze(hand, previous=previous, context=context)
        result["candidates"][0]["ukeire"] += 1
        return result

    monkeypatch.setattr(check_calls, "analyze_hand", broken)
    with pytest.raises(RuntimeError, match=r"seed=7, step=\d+, seat=[0-3].*进张不符"):
        check_calls.benchmark(first_seed=7, seeds=1)


@pytest.mark.parametrize("args", [(-1, 1, 1), (2**64 - 1, 2, 1), (0, 0, 1), (0, 1, 0)])
def test_invalid_sample_parameters(args):
    with pytest.raises(ValueError):
        check_calls.benchmark(*args)

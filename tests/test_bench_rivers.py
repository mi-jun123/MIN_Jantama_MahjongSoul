"""Slot-level metrics must distinguish missed reads from wrong or shifted reads."""

import csv
import sys
from pathlib import Path

import pytest

pytest.importorskip("PIL")
pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_rivers import MANIFEST, SEATS, compare  # noqa: E402

pytestmark = pytest.mark.vision


def test_public_label_manifest_counts_by_seat_and_preserves_unknowns():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len({r["sha256"] for r in records}) == len(records)
    assert all(r["source_url"].startswith("https://") and len(r["sha256"]) == 64 for r in records)
    totals = [compare(r, [[None] * 18 for _ in SEATS], [False] * 4) for r in records]
    assert sum(t["labelled_tiles"] for t in totals) == 646
    assert sum(t["unlabelled_rivers"] for t in totals) == 1
    assert sum(t["riichi_missed"] for t in totals) == 10


def test_dropped_slot_does_not_shift_other_labels():
    expected = dict(zip(SEATS, ["3m 1p 6p", "E", "?", ""], strict=True), riichi="0101")
    read = [[None, "1p", "6p"], ["S", None, None], ["C", None, None], ["5mr", None, None]]
    score = compare(expected, read, [False, True, True, False])
    assert score["correct_tiles"] == 2 and score["skipped_tiles"] == 1
    assert score["wrong_tiles"] == 2 and score["unlabelled_rivers"] == 1
    assert score["riichi_correct"] == score["riichi_missed"] == score["riichi_spurious"] == 1


def test_invalid_label_is_not_ignored():
    record = {**dict.fromkeys(SEATS, ""), "riichi": "0000"}
    rows = [[None] * 18 for _ in SEATS]
    with pytest.raises(ValueError):
        compare({**record, "self": "0x"}, rows, [False] * 4)
    with pytest.raises(ValueError):
        compare({**record, "riichi": "--00"}, rows, [False] * 4)

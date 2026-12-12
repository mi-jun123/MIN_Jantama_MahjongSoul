"""Small deterministic coverage and fault injection for the pre-call verifier."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_reactions  # noqa: E402


def test_seeded_counts_and_short_run():
    report = check_reactions.benchmark(first_seed=0, seeds=2)
    assert report["windows"] == 48
    assert report["actions"] == {"chi": 4, "pon": 11, "pass": 33, "check": 0}
    assert report["recommendations"] == report["legal_combinations"] == report["legal_discards"] == 15
    assert sum(report["routes"].values()) == 15
    assert report["routes"]["toitoi"] == 1
    assert check_reactions.benchmark(seeds=1, steps=1)["windows"] == 0


def test_longer_run_reaches_south_and_exercises_all_four_new_routes():
    report = check_reactions.benchmark(seeds=1, steps=2000)
    assert report["window_round_winds"]["E"] and report["window_round_winds"]["S"]
    assert all(report["window_seat_winds"].values())
    for key in ("actions", "window_seat_winds", "window_round_winds"):
        assert sum(report[key].values()) == report["windows"]
    assert all(report["routes"][key] for key in ("seat_wind", "round_wind", "double_wind", "toitoi"))


def test_cli_writes_the_same_json_it_prints(tmp_path, capsys):
    path = tmp_path / "reports" / "reactions.json"
    check_reactions.main(["--first-seed", "22", "--seeds", "1", "--steps", "145", "--output", str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["first_seed"] == 22 and report["routes"]["double_wind"] == 1


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        ({"consumed": ["?", "?"]}, "非法吃碰组合"),
        ({"discard": "?"}, "非法后续舍牌"),
        ({"shanten": 9}, "向听数不符"),
        ({"reason": "连风牌（自风、场风），听牌。"}, "役种路线"),
    ],
)
def test_rejected_advice_reports_seed_step_seat_and_does_not_publish_results(
    monkeypatch, tmp_path, capsys, patch, error
):
    advise = check_reactions.advise_call

    def broken(*args, **kwargs):
        result = advise(*args, **kwargs)
        if result["action"] in ("chi", "pon"):
            result.update(patch)
        return result

    monkeypatch.setattr(check_reactions, "advise_call", broken)
    output = tmp_path / "failed.json"
    with pytest.raises(SystemExit) as failure:
        check_reactions.main(["--seeds", "1", "--output", str(output)])
    assert failure.value.code != 0 and not output.exists()
    message = capsys.readouterr().err
    assert re.search(r"seed=0, step=\d+, seat=[0-3]", message) and error in message


@pytest.mark.parametrize("args", [(-1, 1, 1), (2**64 - 1, 2, 1), (0, 0, 1), (0, 1, 0)])
def test_invalid_seed_ranges_and_steps(args):
    with pytest.raises(ValueError):
        check_reactions.benchmark(*args)

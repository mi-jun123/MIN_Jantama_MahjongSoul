"""The protocol and trust boundaries must remain testable without optional models."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from riichienv import Action
from riichienv import ActionType as A

from quehun.mortal import ModelError, MortalPolicy
from quehun.mortal.artifacts import Artifact
from quehun.mortal.policy import _action_index, _seat_prefix


def test_download_is_atomic_and_verified_files_are_offline(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import setup_model

    model = Artifact("tiny.onnx", 4, sha256(b"data").hexdigest())
    path = tmp_path / model.filename
    path.write_bytes(b"previous")
    calls = []

    def download(url, timeout):
        calls.append(url)
        return BytesIO(b"fake" if len(calls) == 1 else b"data")

    monkeypatch.setattr(setup_model, "urlopen", download)
    with pytest.raises(ModelError):
        setup_model.install(model, tmp_path, check=True)
    assert not calls
    with pytest.raises(ModelError):
        setup_model.install(model, tmp_path)
    assert path.read_bytes() == b"previous"
    setup_model.install(model, tmp_path)
    assert path.read_bytes() == b"data"
    setup_model.install(model, tmp_path)
    setup_model.install(model, tmp_path, check=True)
    assert calls == [model.url, model.url]
    assert list(tmp_path.iterdir()) == [path]


def test_no_implicit_download_or_unverified_model(tmp_path):
    with pytest.raises(ModelError, match="setup_model"):
        MortalPolicy(directory=tmp_path)
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "mortal.onnx").write_bytes(b"invalid")
    with pytest.raises(ModelError, match="SHA-256"):
        MortalPolicy(directory=tmp_path)
    asset = Artifact("tiny.onnx", 4, sha256(b"data").hexdigest())
    (tmp_path / asset.filename).write_bytes(b"data")
    assert asset.load(tmp_path) == b"data"
    for bad in (b"fake", b"data+", b"dat"):
        (tmp_path / asset.filename).write_bytes(bad)
        with pytest.raises(ModelError):
            asset.load(tmp_path)


def test_every_discard_code_including_red_fives():
    for tile in range(136):
        expected = {16: 34, 52: 35, 88: 36}.get(tile, tile // 4)
        assert _action_index(Action(A.DISCARD, tile)) == expected


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (Action(A.RIICHI), 37),
        (Action(A.CHI, 12, [20, 16]), 38),
        (Action(A.CHI, 12, [16, 8]), 39),
        (Action(A.CHI, 12, [4, 8]), 40),
        (Action(A.PON), 41),
        (Action(A.ANKAN), 42),
        (Action(A.DAIMINKAN), 42),
        (Action(A.KAKAN), 42),
        (Action(A.RON), 43),
        (Action(A.TSUMO), 43),
        (Action(A.KYUSHU_KYUHAI), 44),
        (Action(A.PASS), 45),
    ],
)
def test_non_discard_codes(action, expected):
    assert _action_index(action) == expected


def test_reject_three_player_actions():
    with pytest.raises(ModelError):
        _action_index(Action(A.KITA))


def test_prefix_masks_other_seats_and_does_not_mutate_source():
    events = [
        {"type": "start_kyoku"},
        {"type": "hora"},
        {"type": "start_kyoku", "tehais": [[tile] * 13 for tile in ("C", "P", "N", "E")]},
        {"type": "tsumo", "actor": 0, "pai": "2m"},
        {"type": "dahai", "actor": 0, "pai": "1p"},
        {"type": "tsumo", "actor": 1, "pai": "5pr"},
    ]
    original = deepcopy(events)
    seat = SimpleNamespace(events=events, player_id=1)
    prefix = _seat_prefix(seat)
    assert len(prefix) == 4
    assert prefix[0]["tehais"] == [["?"] * 13, ["P"] * 13, ["?"] * 13, ["?"] * 13]
    assert [e["pai"] for e in prefix[1:]] == ["?", "1p", "5pr"]
    assert original == events
    events.append({"type": "end_kyoku"})
    with pytest.raises(ModelError):
        _seat_prefix(seat)
    with pytest.raises(ModelError):
        _seat_prefix(SimpleNamespace(player_id=1, events=events[-1:]))

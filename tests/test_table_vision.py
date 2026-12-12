"""The public regions are opt-in, stateless, and independent of the game engine."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from quehun import server, vision
from quehun.table_vision import inspect_table

Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")
faces = pytest.importorskip("quehun.faces")
rivers = pytest.importorskip("quehun.rivers")
indicators = pytest.importorskip("quehun.indicators")
marks = pytest.importorskip("quehun.riichi_marks")
pytestmark = pytest.mark.vision


def encoded(color="black", size=(1440, 810)):
    out = BytesIO()
    Image.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def sample_slot(seat, index, side=False, strength=3.0):
    return rivers.Slot(seat, index, side, 32, 42, 30, 40, strength)


def test_one_winner_per_slot_keeps_discard_order_and_rejects_ambiguous_manzu():
    row, sideways = rivers._select(
        [
            (sample_slot(1, 3), "5pr", 0.965, 0.12),
            (sample_slot(1, 3, True), "F", 0.92, 0.06),
            (sample_slot(1, 2), "1m", 0.92, 0.043),
            (sample_slot(1, 0), "E", 0.94, 0.09),
            (sample_slot(2, 1, True), "7p", 0.98, 0.11),
            (sample_slot(0, 1, True, 2.2), "5p", 0.92, 0.07),
            (sample_slot(0, 0), "P", 0.83, 0.33),
        ]
    )
    assert row[1][:4] == ["E", None, None, "5pr"]
    assert row[2][1] == "7p"
    assert not any(row[0]) and not any(row[3])
    assert sideways == [False, False, True, False]


def test_blank_frame_has_no_table_and_no_candidates(monkeypatch):
    monkeypatch.setattr(faces, "references", lambda: np.ones((2, 37, 451)))
    reply = inspect_table(encoded())
    assert reply["context"] is None and reply["note"] and reply["ms"] >= 0
    assert "candidates" not in reply
    with pytest.raises(ValueError):
        inspect_table(encoded(size=(640, 360)))
    with pytest.raises(ValueError):
        inspect_table(b"bad")
    with pytest.raises(ValueError):
        inspect_table(b"")
    monkeypatch.setattr(faces, "references", lambda: None)
    with pytest.raises(vision.VisionUnavailable):
        inspect_table(encoded())


def test_mask_including_opposite_third_row_and_no_retained_table(monkeypatch):
    monkeypatch.setattr(faces, "references", lambda: np.ones((2, 37, 451)))

    def masked_only(image):
        a = np.asarray(image)
        allow = np.zeros((810, 1440), dtype=bool)
        allow[:162, :288] = True
        allow[146:664, 360:1080] = True
        allow[88:146, 504:936] = True
        assert a[allow].min() == 255
        assert not a[~allow].any()
        return ["4s"]

    monkeypatch.setattr(indicators, "read_indicators", masked_only)
    monkeypatch.setattr(
        rivers, "read_rivers", lambda im: ([[], ["E", "1p"], ["N"], []], [False, True, False, False])
    )
    monkeypatch.setattr(marks, "read_riichi_marks", lambda im: [False, True, True, False])
    monkeypatch.setattr(server, "Session", lambda *_: pytest.fail("Table scan created a session"))
    with TestClient(server.create_app(), base_url="http://127.0.0.1") as client:
        path = "/api/live/table"
        png = {"Content-Type": "image/png"}
        body = encoded("white")
        result = client.post(path, headers=png, content=body)
        assert result.status_code == 200
        assert result.headers["cache-control"] == "no-store"
        reply = result.json()
        assert set(reply) == {"context", "note", "ms"}
        assert reply["context"] == {
            "indicators": ["4s"],
            "rivers": [[], ["E", "1p"], ["N"], []],
            "riichi": [False, True, True, False],
            "melds": [],
        }
        hand = "1m 3m 4m 7m 9m 1p 3p 4p 9p 5sr 8s 9s P E".split()
        with_table = client.post(
            "/api/live/hand", json={"hand": hand, "context": reply["context"]}
        ).json()
        assert with_table["context_used"]
        assert not client.post("/api/live/hand", json={"hand": hand}).json()["context_used"]
        assert (
            client.post(path, headers={**png, "Origin": "https://example.org"}, content=body).status_code
            == 403
        )
        assert client.post(path, json={}).status_code == 415
        assert client.post(path, headers=png, content=b"x" * (vision.MAX_BYTES + 1)).status_code == 413
        assert client.post(path, headers=png, content=b"not a png").status_code == 422
        monkeypatch.setattr(faces, "references", lambda: None)
        assert client.post(path, headers=png, content=body).status_code == 503


def test_impossible_shared_inventory_cannot_create_a_safe_tile(monkeypatch):
    monkeypatch.setattr(faces, "references", lambda: np.ones((2, 37, 451)))
    monkeypatch.setattr(indicators, "read_indicators", lambda image: ["N"])
    monkeypatch.setattr(
        rivers, "read_rivers", lambda im: ([["N", "N"], ["N", "N"], [], []], [False, True, False, False])
    )
    monkeypatch.setattr(marks, "read_riichi_marks", lambda im: [False, False, True, False])
    result = inspect_table(encoded())
    assert "冲突" in result["note"]
    assert result["context"]["rivers"] == [[], [], [], []]
    assert result["context"]["riichi"] == [False, False, True, False]
    assert result["context"]["indicators"] == ["N"]


def test_river_view_shape_and_blank_ink_has_no_detection(monkeypatch):
    blank = Image.new("RGB", (1440, 810))
    monkeypatch.setattr(faces, "references", lambda: np.ones((1, 37, 451)))
    # Exercise the full geometric path independently of the score detector.
    monkeypatch.setattr(rivers, "locate_scoreboard", lambda image: (720, 316, 1))
    assert rivers.read_rivers(blank) == ([[], [], [], []], [False] * 4)
    assert rivers.read_rivers(blank.resize((720, 405))) == ([[], [], [], []], [False] * 4)
    views = list(rivers._views(blank, (748, 384, 0.84)))
    assert len(views) == 4 and all(v.size == (288, 221) for v in views)

import json
import socket
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import bench_vision as bench  # noqa: E402


def test_compact_order_red_fives_open_hand_and_draw():
    assert bench.parse_tiles("305m 0p0s1234567z") == [
        "3m",
        "5mr",
        "5m",
        "5pr",
        "5sr",
        "E",
        "S",
        "W",
        "N",
        "P",
        "F",
        "C",
    ]
    row = dict(hand="12p11340s", draw="2s", melds="789p 777z")
    assert bench.truth(row) == (["1p", "2p", "1s", "1s", "3s", "4s", "5sr", "2s"], "ready")
    assert bench.truth(dict(hand="123m123p123s1112z", draw=""))[1] == "waiting"
    assert bench.truth(dict(hand="123m123p123s1112z", draw="2z"))[1] == "complete"
    assert bench.truth(dict(hand="", draw="")) == ([], "checking")


@pytest.mark.parametrize(
    ("hand", "draw"),
    [("8z", ""), ("0z", ""), ("1m2", ""), ("111m", ""), ("0m", "0m"), ("1s", "11z"), ("11s", "2s")],
)
def test_bad_labels_fail_instead_of_polluting_denominators(hand, draw):
    with pytest.raises(ValueError):
        bench.truth(dict(hand=hand, draw=draw))


def test_alignment_does_not_count_missing_tile_as_many_substitutions():
    truth = ["E", "5mr", "1p", "3s"]
    assert bench.tile_errors(truth, ["E", "1p", "3s"]) == [{"kind": "missing", "position": 2}]
    assert bench.tile_errors(truth, [*truth, "W"]) == [{"kind": "extra", "read_position": 5}]
    assert bench.tile_errors(truth, ["E", "5m", "1p", "3s"]) == [
        dict(kind="replace", position=2, read_position=2, expected="5mr", read="5m")
    ]


def test_false_positive_denominator_is_distinct_from_wrong_advice_and_rejection():
    report = bench.summarize(
        [
            dict(expected="ready", actual="ready", errors=[]),
            dict(expected="ready", actual="ready", errors=[{"kind": "replace"}]),
            dict(expected="ready", actual="checking", errors=[]),
            dict(expected="waiting", actual="ready", errors=[{"kind": "extra"}]),
            dict(expected="complete", actual="complete", errors=[]),
        ]
    )
    assert report["samples"] == 5
    assert report["false_positive_rate"] == 0.5
    assert report["incorrect_recommendation_rate"] == 0.666667
    assert report["recommendation_coverage"] == 0.333333
    assert report["rates"]["checking"] == 0.2
    assert report["exact_hand_rate"] == 0.6
    assert report["exact_hand_and_status_rate"] == 0.4
    assert len(report["exceptions"]) == 3
    none = bench.summarize([dict(expected="ready", actual="checking", errors=[])])
    assert none["false_positive_rate"] is None
    assert none["incorrect_recommendation_rate"] is None
    with pytest.raises(ValueError, match="empty"):
        bench.summarize([])


@pytest.mark.parametrize("name", ["../x.jpg", r"..\x.jpg", "https://example.invalid/a.jpg", "D:x.jpg"])
def test_csv_cannot_reference_other_directories_or_urls(tmp_path, name):
    with pytest.raises(ValueError, match="local filename"):
        bench._local_file(tmp_path, name)


def test_mixed_manifest_requires_explicit_scope_and_excludes_unlabelled_controls(tmp_path):
    child = tmp_path / "labels"
    child.mkdir()
    fixture = tmp_path / "fixture.jpg"
    fixture.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="allowed image directory"):
        bench._local_file(child, "../fixture.jpg")
    assert bench._local_file(child, "../fixture.jpg", tmp_path).resolve() == fixture
    with pytest.raises(ValueError, match="allowed image directory"):
        bench._local_file(child, "../../outside.png", tmp_path)
    report = bench.summarize(
        [
            dict(expected="ready", actual="ready", errors=[]),
            dict(expected="checking", actual="checking", errors=[]),
            dict(expected="checking", actual="ready", errors=[]),
        ]
    )
    assert report["samples"] == 3
    assert report["labelled_hands"] == report["exact_hands"] == 1
    assert report["exact_hand_and_status_rate"] == 1.0
    assert report["correctly_rejected_controls"] == 1
    assert report["correct_frame_rate"] == 0.666667
    assert report["false_positive_rate"] == 0.5


@pytest.mark.parametrize("kind", ["PNG", "JPEG"])
def test_band_is_in_memory_bottom_crop_never_upscaled(kind):
    image = pytest.importorskip("PIL.Image")
    raw = BytesIO()
    source = image.new("RGB", (800, 501), "red")
    source.paste("blue", (0, 361, 800, 501))
    source.save(raw, format=kind)
    for width, size in [(400, (400, 70)), (1440, (800, 140))]:
        band = bench.hand_band(raw.getvalue(), {"width": "800", "height": "501"}, width, 0.72)
        with image.open(BytesIO(band)) as parsed:
            assert parsed.format == "JPEG"
            assert parsed.size == size
            assert parsed.getpixel((1, 10))[2] > 240
    with pytest.raises(ValueError, match="dimensions"):
        bench.hand_band(raw.getvalue(), {"height": "500"}, 1440, 0.72)


def test_cli_no_network_no_image_persistence_private_summary_and_local_verification(
    tmp_path, monkeypatch, capsys
):
    def offline(*args, **kwargs):
        pytest.fail("network access")

    monkeypatch.setattr(socket, "socket", offline)
    monkeypatch.setattr(bench, "version", lambda _: "test")
    monkeypatch.setattr(bench, "hand_band", lambda raw, row, width, top: b"crop")
    url = "https://private.invalid/file?token=secret"
    raw = b"synthetic placeholder"
    digest = sha256(raw).hexdigest()
    (tmp_path / "private.png").write_bytes(raw)
    sidecar = tmp_path / "private.url.txt"
    sidecar.write_text(url, encoding="utf-8")
    (tmp_path / "verified.csv").write_text(
        "filename,hand,draw,notes,url,sha256\n"
        f"private.png,123m123p123s1112z,3z,confidential,{url},{digest}\n",
        encoding="utf-8-sig",
    )
    count = 0

    def frame(data):
        nonlocal count
        count += 1
        assert data == b"crop"
        return {"status": "ready", "hand": bench.parse_tiles("123m123p123s11123z")}

    monkeypatch.setattr(bench.live, "_frame", frame)
    clock = iter((0, 1, 1, 1.002, 2, 2.001, 3, 3.007, 4, 4.004))
    monkeypatch.setattr(bench, "perf_counter", lambda: next(clock))
    before = set(tmp_path.iterdir())
    output = tmp_path / "report.json"
    argv = ["bench", str(tmp_path), "--verify", "--repeat", "4", "--top", "72", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    text = capsys.readouterr().out
    report = json.loads(text)
    assert report == json.loads(output.read_text(encoding="utf-8"))
    assert set(tmp_path.iterdir()) == before | {output}
    assert report["samples"] == report["correct_recommendations"] == 1
    assert count == 5
    assert report["frame_ms"] == {"cold": 1000, "warm_calls": 4, "p50": 2, "p95": 7}
    assert report["settings"]["top"] == 0.72
    for private in ("private", "secret", "confidential", digest, "123m", tmp_path.name):
        assert private not in text
    sidecar.write_text("different", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2: URL"):
        bench.benchmark(tmp_path, verify_url=True)
    (tmp_path / "private.png").write_bytes(raw + b"!")
    with pytest.raises(ValueError, match="line 2: SHA-256"):
        bench.benchmark(tmp_path, verify_sha256=True)


def test_nondeterministic_readings_fail_without_silently_selecting_best_attempt(tmp_path, monkeypatch):
    (tmp_path / "verified.csv").write_text("filename,hand,draw\nfoo.jpg,1s,2m\n", encoding="utf-8")
    monkeypatch.setattr(bench, "_sample", lambda *args: b"image")
    monkeypatch.setattr(bench, "hand_band", lambda *args: b"band")
    readings = iter((["1s", "2m"], ["1s", "3m"]))
    monkeypatch.setattr(bench.live, "_frame", lambda _: {"status": "ready", "hand": next(readings)})
    with pytest.raises(ValueError, match="inconsistent"):
        bench.benchmark(tmp_path)

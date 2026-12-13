"""Check teacher selection, padding and manifest integrity without model weights."""

from copy import deepcopy

import pytest

from quehun.research import audit, dataset

np = pytest.importorskip("numpy")
pilot = pytest.importorskip("quehun.research.pilot_data")
cache = pilot.cache


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    # Substitute rule-generated trajectories in temporary files. These probes
    # exercise the seat metadata, split, replay and cache contract only.
    root = tmp_path_factory.mktemp("pilot")
    source, target = root / "source", root / "cache"
    simulate = dataset._simulate
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dataset, "version", lambda _: "1.0")
        patch.setattr(dataset, "_simulate", lambda seed, policy, pace: simulate(seed, "rules", pace))
        builds = [dataset.build_dataset(source, seeds=2, policy=p) for p in ("mortal", "mix2")]
    verified = audit.audit_dataset(source, replay=True, expected_runs=builds)
    tables = {}
    for policy in ("mortal", "mix2"):
        opts = dict(root=source, cache_dir=target, policy=policy, split="train", audit=verified)
        tables[policy] = dict(**opts, cache_report=cache.build_cache(**opts))
    return tables


@pytest.mark.parametrize("policy", ["mortal", "mix2"])
def test_teacher_rows_and_local_choice_survive_filtering_and_padding(tables, policy):
    opts = tables[policy]
    selected = pilot.load_samples(**opts)
    assert selected.games == 2 and selected.seeds == frozenset({0, 1})
    rows = [
        row
        for game in dataset.iter_games(opts["root"], "train", policy=policy)
        for row in game["samples"]
        if policy == "mortal" or row["input"]["seat"] == 2
    ]
    assert len(selected) == len(rows)
    np.testing.assert_array_equal(selected.seat, [r["input"]["seat"] for r in rows])
    np.testing.assert_array_equal(selected.current_score, [r["input"]["scores"][0] for r in rows])
    assert selected.seed.dtype == np.uint64
    np.testing.assert_array_equal(
        selected.seed,
        [
            game["meta"]["seed"]
            for game in dataset.iter_games(opts["root"], "train", policy=policy)
            for row in game["samples"]
            if policy == "mortal" or row["input"]["seat"] == 2
        ],
    )
    sizes = np.array([len(row["input"]["actions"]) for row in rows])
    np.testing.assert_array_equal(np.diff(selected.offsets), sizes)
    for key in ("choice", "rank", "score"):
        label = "action" if key == "choice" else key
        np.testing.assert_array_equal(getattr(selected, key), [r["label"][label] for r in rows])
    indices = np.array([len(rows) - 1, sizes.argmin(), sizes.argmax(), 0, 0])
    states, actions, mask, choice, rank, score = selected.batch(indices)
    assert states.shape == (5, 640) and actions.shape == (5, sizes.max(), 128)
    assert mask.dtype == np.bool_ and mask.shape == actions.shape[:2] and not mask.all()
    assert np.all(actions[~mask] == 0) and np.all(mask[np.arange(5), choice])
    assert choice.dtype == rank.dtype == score.dtype == np.int64
    for i, idx in enumerate(indices):
        x, moves = cache.features.encode(rows[idx]["input"])
        np.testing.assert_array_equal(states[i], x)
        np.testing.assert_array_equal(actions[i, mask[i]], moves)
    states.fill(99)
    assert selected.states.max() <= 1
    for bad in ([], [-1], [len(selected)], [True], [0.5], [[0]]):
        with pytest.raises(ValueError):
            selected.batch(bad)


def test_reject_untrusted_reports_and_disallowed_inputs_before_opening_games(tables, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("disallowed split, strategy or unverified report reached a game")

    monkeypatch.setattr(dataset, "load_game", forbidden)
    for change in ({"split": "test"}, {"policy": "rules"}, {"policy": "unknown"}):
        with pytest.raises(ValueError):
            pilot.load_samples(**{**tables["mortal"], **change})
    for name, key, value in [
        ("audit", "replay", False),
        ("audit", "matched_runs", False),
        ("audit", "audit_version", True),
        ("cache_report", "matched_audit", 1),
        ("cache_report", "samples", 0),
        ("cache_report", "policy", "mix2"),
        ("cache_report", "split", "test"),
        ("cache_report", "feature_version", "other"),
        ("cache_report", "encoder_sha256", "other"),
        ("cache_report", "source_sha256", "other"),
    ]:
        opts = deepcopy(tables["mortal"])
        opts[name][key] = value
        with pytest.raises(ValueError):
            pilot.load_samples(**opts)


@pytest.mark.parametrize("field", ["actions", "sha256", "source"])
def test_full_group_verified_even_if_only_one_seat_will_be_used(tables, field):
    opts = deepcopy(tables["mix2"])
    if field == "actions":
        opts["cache_report"][field] -= 1
    elif field == "sha256":
        opts["cache_report"][field] = "0" * 64
    else:
        opts["audit"]["sources"]["mix2"]["code_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        pilot.load_samples(**opts)

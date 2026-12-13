"""Structural controls only. No model fitting or policy comparison."""

from types import SimpleNamespace

import pytest

from quehun.research import audit, dataset

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
control = pytest.importorskip("quehun.research.controls")
probe = pytest.importorskip("quehun.research.network_probe")
features = pytest.importorskip("quehun.research.features")


def test_three_public_distinctions_and_one_outcome_per_decision():
    report = probe.probe_control()
    assert report["state_width"] == 790
    assert report["shapes"] == {"policy": [1, 14], "rank": [1, 4], "score": [1]}
    assert report["state_outcomes_invariant"] and report["policy_follows_permutation"]
    assert len(report["synthetic_pairs"]) == 3
    for pair in report["synthetic_pairs"].values():
        assert pair["state_changed"] and pair["same_choices"]


def test_same_hand_copies_share_one_class_but_red_and_drawn_fives_remain_distinct():
    state = probe.examples()["riichi_timing"][0]
    for slot, tile in [(0, "5m"), (1, "5mr"), (2, "5m"), (13, "5m")]:
        state["hand"][slot] = state["actions"][slot]["tile"] = tile
    state["drawn"] = "5m"
    original, raw = features.encode(state)
    expanded, legal, groups = control.control_inputs(state)
    assert groups.raw_to_group[0] == groups.raw_to_group[2]
    assert len({groups.raw_to_group[i] for i in (0, 1, 13)}) == 3
    assert legal.shape == (13, features.ACTION_SIZE)
    assert not legal[:, 102].any() and raw[:, 102].all()
    np.testing.assert_array_equal(original, expanded[: features.STATE_SIZE])
    assert expanded.dtype == np.float32 and np.isfinite(expanded).all()
    state["actions"][0], state["actions"][2] = state["actions"][2], state["actions"][0]
    alternate, moved, _ = control.control_inputs(state)
    np.testing.assert_array_equal(expanded, alternate)
    np.testing.assert_array_equal(legal, moved)


def test_unknown_timing_is_distinct_from_no_passes_and_mismatch_fails_closed(monkeypatch):
    state = probe.examples()["riichi_timing"][0]
    events = [
        {"type": "start_kyoku"},
        {"type": "reach_accepted", "actor": 1},
        {"type": "dahai", "actor": 2, "pai": "7p"},
    ]
    monkeypatch.setattr(control, "visible_input", lambda obs: state)
    unknown, _, _ = control.control_inputs(state)
    prefix, _, _ = control.control_inputs(state, observation=SimpleNamespace(events=events[:-1]))
    known, _, _ = control.control_inputs(state, observation=SimpleNamespace(events=events))
    assert unknown[-103] == 0 and prefix[-103] == known[-103] == 1
    assert not prefix[-102:].any()
    assert known[-102:].sum() == 1 and known[-102 + control.KINDS["7p"]] == 1
    monkeypatch.setattr(control, "visible_input", lambda obs: {})
    with pytest.raises(ValueError, match="不匹配"):
        control.control_inputs(state, observation=SimpleNamespace(events=events))


@torch.inference_mode()
def test_mask_ignored_by_pool_and_any_unmasked_row_required():
    model = control.StateControl().eval()
    table, moves, _ = control.control_inputs(probe.examples()["red_ownership"][0])
    stat = torch.tensor(table[None])
    choices = torch.tensor(moves[None])
    mask = torch.ones(choices.shape[:2], dtype=torch.bool)
    a = model(stat, choices, mask)
    pad = torch.full((1, 2, 128), torch.nan)
    padded = torch.cat([choices, pad], dim=1)
    b = model(stat, padded, torch.cat([mask, torch.zeros(1, 2, dtype=torch.bool)], dim=1))
    assert torch.isneginf(b.policy[:, -2:]).all()
    torch.testing.assert_close(a.policy, b.policy[:, :-2])
    torch.testing.assert_close(a.rank, b.rank)
    torch.testing.assert_close(a.score, b.score)
    with pytest.raises(ValueError):
        model(stat, choices, ~mask)


def test_action_menu_information_and_unresolved_discard(monkeypatch):
    # Isolate the effect of adding a legal row. These are projection fixtures,
    # not a claim that every synthetic menu is reachable from the same history.
    state = probe.examples()["riichi_timing"][0]
    state["hand"] = "2m 3m 4m 6m 7m 8m 3p 4p 5p 6p 6p 3s 4s".split()
    state["drawn"] = None
    state["rivers"][3][-1]["tile"] = "5s"
    state["last_discard"] = {"seat": 3, "tile": "5s"}
    reply = {"slot": None, "tsumogiri": False, "consumed": []}
    state["actions"] = [
        dict(reply, type="chi", tile="5s", consumed=["3s", "4s"]),
        dict(reply, type="none", tile=None),
    ]
    other = dict(state, actions=[*state["actions"], dict(reply, type="ron", tile="5s")])
    x, a = features.encode(state)
    y, b = features.encode(other)
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a, b[:2])
    monkeypatch.setattr(control, "visible_input", lambda obs: state)
    first, _, _ = control.control_inputs(state, observation=SimpleNamespace(events=[]))
    second, _, _ = control.control_inputs(other)
    assert first[-103] == 0  # Do not mark an unresolved discard as passed.
    assert np.count_nonzero(first != second) == 1


def test_control_loss_conditions_only_the_policy_on_the_group_choice():
    pred = control.StatePrediction(
        policy=torch.tensor([[2.0, -1.0, -torch.inf]]),
        rank=torch.tensor([[1.0, 0.0, -1.0, 0.0]]),
        score=torch.tensor([0.5]),
    )
    targets = torch.tensor([4]), torch.tensor([20000])
    a = control.control_loss(pred, torch.tensor([0]), *targets)
    b = control.control_loss(pred, torch.tensor([1]), *targets)
    assert (b.policy - a.policy).item() == pytest.approx(3.0)
    assert a.rank == b.rank and a.score == b.score == 0.5
    with pytest.raises(ValueError, match="合法"):
        control.control_loss(pred, torch.tensor([2]), *targets)
    with pytest.raises(ValueError, match="每条记录"):
        control.control_loss(pred._replace(rank=pred.rank[:, None]), torch.tensor([0]), *targets)


@torch.inference_mode()
def test_control_with_verified_timing_matches_replay_and_maps_recorded_teacher_label(tmp_path):
    dataset.build_dataset(tmp_path, policy="rules", first_seed=0, seeds=1)
    game = next(dataset.iter_games(tmp_path, "train", policy="rules"))
    observed = []
    model = control.StateControl().eval()

    def check(obs, state, choice):
        if observed or "missing_candidate" not in timing._window(obs, state, choice):
            return
        x, moves, groups = control.control_inputs(state, observation=obs)
        assert x[-103] and x[-102:].any()
        assert choice in groups.members[groups.raw_to_group[choice]]
        legal = torch.ones(1, len(moves), dtype=torch.bool)
        pred = model(torch.from_numpy(x[None]), torch.from_numpy(moves[None]), legal)
        observed.append((pred, groups.raw_to_group[choice], state["seat"]))

    from quehun.research import timing_probe as timing

    audit._replay(game, None, observer=check)
    assert len(observed) == 1
    pred, group, seat = observed[0]
    target = next(row["label"] for row in game["samples"] if row["input"]["seat"] == seat)
    losses = control.control_loss(
        pred, torch.tensor([group]), torch.tensor([target["rank"]]), torch.tensor([target["score"]])
    )
    assert all(torch.isfinite(x) for x in losses)

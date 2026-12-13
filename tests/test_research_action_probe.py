"""Pure diagnostics on projected legal rows, without a model or a game."""

import json
from copy import deepcopy
from math import log

import pytest

np = pytest.importorskip("numpy")
probe = pytest.importorskip("quehun.research.action_probe")


def discard(tile, slot, drawn=False):
    return {"type": "dahai", "tile": tile, "consumed": [], "slot": slot, "tsumogiri": drawn}


def test_zero_logits_give_equal_distinct_prior_only_after_pooling():
    report = json.loads(json.dumps(probe.probe_aliases(), allow_nan=False))
    assert report["tiles"] == ["2m", "2m", "9m"] and report["logits"] == [0, 0, 0]
    assert report["group_tiles"] == ["2m", "9m"]
    assert report["raw_to_group"] == [0, 0, 1] and report["representatives"] == [0, 2]
    assert report["group_probabilities_before"] == pytest.approx([2 / 3, 1 / 3])
    assert report["group_probabilities_after"] == [0.5, 0.5]


def test_raw_indices_round_trip_without_merging_tsumogiri_red_or_reach():
    state = {
        "actions": [
            discard("5m", 1),
            discard("5mr", 0),
            discard("5m", 2),
            discard("5m", 13, drawn=True),
            {"type": "reach", "tile": None, "consumed": [], "slot": None, "tsumogiri": False},
        ]
    }
    saved = deepcopy(state)
    groups = probe.group_actions(state)
    assert state == saved
    assert groups.raw_to_group == (0, 1, 0, 2, 3)
    assert groups.members == ((0, 2), (1,), (3,), (4,))
    assert groups.representatives == (0, 1, 3, 4)
    for raw, group in enumerate(groups.raw_to_group):
        assert raw in groups.members[group]
        assert groups.raw_to_group[groups.representatives[group]] == group


@pytest.mark.parametrize(
    "kind, tile, combinations",
    [
        ("chi", "4m", [["2m", "3m"], ["3m", "5m"], ["3m", "5mr"], ["5m", "6m"]]),
        ("pon", "5m", [["5m", "5m"], ["5m", "5mr"]]),
    ],
)
def test_consumed_combinations_stay_separate(kind, tile, combinations):
    actions = [
        {"type": kind, "tile": tile, "consumed": used, "slot": None, "tsumogiri": False}
        for used in combinations
    ]
    actions.append({"type": "none", "tile": None, "consumed": [], "slot": None, "tsumogiri": False})
    groups = probe.group_actions({"actions": actions})
    assert groups.raw_to_group == groups.representatives == tuple(range(len(actions)))


def test_logmeanexp_is_stable_and_preserves_singletons_and_source():
    groups = probe.group_actions({"actions": [discard("E", 1), discard("S", 2), discard("E", 0)]})
    logits = np.array([log(2), -17, log(6)])
    original = logits.copy()
    np.testing.assert_allclose(groups.logmeanexp(logits), [log(4), -17])
    np.testing.assert_array_equal(logits, original)
    np.testing.assert_allclose(groups.logmeanexp([2000, 4, -2000]), [2000 - log(2), 4])
    np.testing.assert_array_equal(groups.logmeanexp([-2000, 4, -2000]), [-2000, 4])


@pytest.mark.parametrize("scores", [[0], [[0, 0]], [0, np.inf], [0, -np.inf], [0, np.nan], ["0", "1"]])
def test_reject_padding_or_invalid_logits(scores):
    groups = probe.group_actions({"actions": [discard("E", 0), discard("E", 1)]})
    with pytest.raises(ValueError):
        groups.logmeanexp(scores)

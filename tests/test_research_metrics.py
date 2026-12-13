"""Validation uses decision counts, legal actions and observed outcomes only."""

import json
from math import log

import pytest

np = pytest.importorskip("numpy")
ValidationMetrics = pytest.importorskip("quehun.research.metrics").ValidationMetrics


def _batch():
    policy = np.log([[3, 1, 1], [1, 1, 8], [2, 3, 99]])
    policy[0, 2] = -np.inf
    return {
        "policy": policy,
        "mask": np.array([[True, True, False], [True] * 3, [True, True, False]]),
        "choice": np.array([0, 2, 0], dtype=np.int32),
        "rank": np.log([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 9]]),
        "target_rank": np.array([4, 1, 4]),
        "score": np.array([15000, 33000, -3000], dtype=np.float32),
        "target_score": np.array([12000, 35000, -1000]),
        "current_score": np.array([18000, 30000, 7000]),
    }


def test_validation_matches_manual_metrics_and_ignores_both_kinds_of_padding():
    batch = _batch()
    original = batch["policy"].copy()
    metrics = ValidationMetrics()
    with pytest.raises(ValueError):
        metrics.report()
    metrics.update(**batch)
    np.testing.assert_array_equal(batch["policy"], original)
    # Recorded fourth-place probabilities are .25, .25, .75 against outcomes 1, 0, 1.
    expected = {
        "decisions": 3,
        "policy_top1": 2 / 3,
        "policy_top1_tie_aware": 2 / 3,
        "policy_tie_rate": 0,
        "policy_ce": -(log(0.75) + log(0.8) + log(0.4)) / 3,
        "uniform_policy_top1": (0.5 + 1 / 3 + 0.5) / 3,
        "uniform_policy_ce": (2 * log(2) + log(3)) / 3,
        "rank_ce": (2 * log(4) - log(0.75)) / 3,
        "uniform_rank_ce": log(4),
        "fourth_predicted": 1.25 / 3,
        "fourth_observed": 2 / 3,
        "fourth_brier": (0.75**2 + 2 * 0.25**2) / 3,
        "constant_fourth_brier": (2 * 0.75**2 + 0.25**2) / 3,
        "fourth_ece": (0.5 + 0.25) / 3,
        "score_mae": 7000 / 3,
        "current_score_mae": 19000 / 3,
    }
    assert json.loads(json.dumps(metrics.report(), allow_nan=False)) == pytest.approx(expected)


def test_tie_aware_top1_is_invariant_to_joint_action_and_label_permutation():
    batch = _batch()
    batch["policy"] = np.array([[2, 2, -np.inf, 1e9], [5, 5, 1, -np.inf], [4, 4, 4, 1e9]])
    batch["mask"] = np.array([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 0]], dtype=bool)
    original, reversed_order = ValidationMetrics(), ValidationMetrics()
    original.update(**batch)
    for key in ("policy", "mask"):
        batch[key] = batch[key][:, ::-1]
    batch["choice"] = 3 - batch["choice"]
    reversed_order.update(**batch)
    before, after = original.report(), reversed_order.report()
    assert before.pop("policy_top1") == 2 / 3
    assert after.pop("policy_top1") == 0
    # The second target is below the tied maximum, so earns no partial credit.
    assert before["policy_top1_tie_aware"] == pytest.approx((1 / 2 + 0 + 1 / 3) / 3)
    assert before["policy_tie_rate"] == 1
    assert after == pytest.approx(before)


def test_only_exact_equal_legal_logits_tie_across_batches():
    batch = _batch()
    batch["policy"] = np.array([[0, 1e-20, -np.inf], [1, 1, 2], [1, 1, 1]])
    metrics = ValidationMetrics()
    metrics.update(**{k: v[:1] for k, v in batch.items()})
    metrics.update(**{k: v[1:] for k, v in batch.items()})
    result = metrics.report()
    assert result["policy_top1"] == 2 / 3
    assert result["policy_top1_tie_aware"] == 0.5
    assert result["policy_tie_rate"] == 1 / 3


def test_unequal_batches_share_calibration_bins_and_allow_variable_action_widths():
    batch = _batch()
    whole, parts = ValidationMetrics(), ValidationMetrics()
    whole.update(**batch)
    first = {k: v[:1] for k, v in batch.items()}
    for key in ("policy", "mask"):
        first[key] = first[key][:, :2]
    parts.update(**first)
    assert parts.report()["fourth_ece"] == pytest.approx(0.75)
    parts.update(**{k: v[1:] for k, v in batch.items()})
    assert parts.report() == pytest.approx(whole.report())


def test_extreme_logits_have_finite_cross_entropy_and_closed_final_bin():
    case = _batch()
    case["rank"] = np.array([[0, 0, 0, 2000], [0, 0, 0, -2000], [0, 0, 0, 2000]])
    case["policy"][0] = [-2000, 2000, -np.inf]
    metrics = ValidationMetrics()
    metrics.update(**case)
    result = metrics.report()
    assert result["fourth_brier"] == result["fourth_ece"] == 0
    assert result["policy_ce"] == pytest.approx((4000 - log(0.8) - log(0.4)) / 3)


@pytest.mark.parametrize(
    "field, change",
    [
        ("policy", lambda a: a[:0]),
        ("policy", lambda a: a[:, :2]),
        ("policy", lambda a: np.where(a == -np.inf, np.nan, a)),
        ("policy", lambda a: np.where(a == -np.inf, np.inf, a)),
        ("policy", lambda a: np.full(a.shape, -np.inf)),
        ("rank", lambda a: a[:, :3]),
        ("rank", lambda a: np.full(a.shape, np.inf)),
        ("mask", lambda a: a.astype(int)),
        ("mask", lambda a: np.zeros_like(a)),
        ("choice", lambda a: a.astype(float)),
        ("choice", lambda a: np.array([-1, 2, 0])),
        ("choice", lambda a: np.array([0, 3, 0])),
        ("choice", lambda a: np.array([0, 2, 2])),
        ("target_rank", lambda a: np.array([0, 1, 4])),
        ("target_rank", lambda a: np.array([1, 5, 4])),
        ("target_rank", lambda a: a.astype(bool)),
        ("score", lambda a: a[:, None]),
        ("score", lambda a: np.full_like(a, np.nan)),
        ("target_score", lambda a: np.full(a.shape, -np.inf)),
        ("current_score", lambda a: a.astype(str)),
        ("current_score", lambda a: a.tolist()),
    ],
)
def test_invalid_batch_rejected_before_any_metric_is_updated(field, change):
    batch = _batch()
    metrics = ValidationMetrics()
    metrics.update(**batch)
    before = metrics.report()
    batch[field] = change(batch[field])
    with pytest.raises(ValueError):
        metrics.update(**batch)
    assert metrics.report() == before

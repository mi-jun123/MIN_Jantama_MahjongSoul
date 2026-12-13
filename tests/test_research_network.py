"""Untrained M6 probes. No optimizer, real games, checkpoints or backward passes."""

import json
from math import log

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
net = pytest.importorskip("quehun.research.network")
probe = pytest.importorskip("quehun.research.network_probe")
samples = pytest.importorskip("quehun.research.pilot_data")
metrics = pytest.importorskip("quehun.research.metrics")


def test_cpu_probe_preserves_random_state_and_respects_legal_permutations():
    initial = torch.get_rng_state()
    report = probe.probe_forward()
    assert torch.equal(torch.get_rng_state(), initial)
    assert report["parameters"] == 178310
    assert report["shapes"] == {"policy": [2, 3], "rank": [2, 3, 4], "score": [2, 3]}
    assert report["illegal_policy_mass"] == 0
    for key in ("equivariant", "normalized", "padding_ignored", "finite_on_legal"):
        assert report[key]
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_loss_does_not_identify_the_outcome_of_the_action_not_taken():
    evidence = probe.probe_unobserved()
    low, high = evidence["cases"]
    assert low["fourth_unselected"] < 0.001 and high["fourth_unselected"] > 0.998
    assert evidence["identical_loss"]
    assert low["points_unselected"] != high["points_unselected"]
    assert low["loss"]["total"] == pytest.approx(log(2) + 0.5 * log(4))


def test_smooth_l1_location_can_differ_from_the_mean():
    report = probe.probe_score_target()
    assert report["mean_points"] == 31000
    assert report["smooth_l1_center_points"] == pytest.approx(25000 + 10000 / 9)
    assert report["loss_at_center"] < report["loss_at_mean"]


def _outputs():
    return net.Prediction(
        torch.tensor([[log(3), 0.0, -torch.inf], [0.0, log(4), 0.0]]),
        torch.tensor(
            [
                [[0.0, 0.0, 0.0, log(3)], [99.0, 0.0, 0.0, 0.0], [0.0] * 4],
                [[0.0] * 4, [0.0] * 4, [log(7), 0.0, 0.0, 0.0]],
            ]
        ),
        torch.tensor([[0.0, 99.0, 0.0], [99.0, 99.0, -1.0]]),
    )


def _targets():
    return torch.tensor([0, 2]), torch.tensor([4, 1]), torch.tensor([30000, -5000])


def test_mixed_width_gather_and_all_three_terms_match_manual_calculation():
    losses = net.supervised_loss(_outputs(), *_targets())
    policy = (-log(3 / 4) - log(1 / 6)) / 2
    rank = (-log(3 / 6) - log(7 / 10)) / 2
    # Score errors of 0.5 and 2 exercise both sides of the beta=1 transition.
    score = (0.125 + 1.5) / 2
    assert [x.item() for x in losses] == pytest.approx(
        [policy + 0.5 * rank + 0.2 * score, policy, rank, score]
    )


@pytest.mark.parametrize(
    "change",
    [
        (0, [-1, 0]),
        (0, [3, 0]),
        (0, [2, 0]),
        (0, [0.0, 1.0]),
        (0, [[0], [1]]),
        (1, [0, 1]),
        (1, [1, 5]),
        (1, [1.0, 1.0]),
        (2, [float("nan"), 0.0]),
        (2, [30000]),
        (2, [True, False]),
        (2, [1j, 0j]),
    ],
)
def test_bad_targets_fail_closed(change):
    targets = list(_targets())
    targets[change[0]] = torch.tensor(change[1])
    with pytest.raises(ValueError):
        net.supervised_loss(_outputs(), *targets)


def test_invalid_prediction_shapes_and_nonfinite_selected_values_are_rejected():
    pred = _outputs()
    for batch in (
        pred._replace(policy=pred.policy[:0]),
        pred._replace(score=pred.score[:, :1]),
        pred._replace(rank=pred.rank[:, :, :3]),
        pred._replace(rank=torch.full_like(pred.rank, torch.nan)),
        pred._replace(policy=torch.full_like(pred.policy, torch.inf)),
    ):
        with pytest.raises(ValueError):
            net.supervised_loss(batch, *_targets())


@torch.inference_mode()
def test_invalid_legal_features_or_empty_rows_are_rejected():
    model = net.ResMLP().eval()
    s, a = torch.zeros(1, 640), torch.zeros(1, 2, 128)
    mask = torch.tensor([[True, False]])
    for args in (
        (s, a, ~torch.ones_like(mask)),
        (s, a, mask.long()),
        (s, a, mask[:1, :1]),
        (s[:, :639], a, mask),
        (s, a[:, :, :127], mask),
        (s[:0], a[:0], mask[:0]),
        (s + torch.inf, a, mask),
        (s, a + torch.nan, mask),
    ):
        with pytest.raises(ValueError):
            model(*args)


def test_evaluation_uses_raw_points_outside_forward_and_checks_eval_mode():
    table = samples.Samples(
        states=np.zeros((2, 640), dtype=np.float32),
        actions=np.zeros((5, 128), dtype=np.float32),
        offsets=np.array([0, 2, 5]),
        choice=np.array([0, 2], dtype=np.int64),
        rank=np.array([4, 1], dtype=np.int64),
        score=np.array([35000, 15000], dtype=np.int64),
        games=1,
        seeds=frozenset({29}),
        seed=np.array([29, 29]),
        seat=np.array([3, 1]),
        current_score=np.array([25000, 10000]),
    )

    class Sentinel(net.ResMLP):
        def forward(self, state, actions, mask):
            assert not torch.is_grad_enabled()
            assert state.shape == (2, 640) and actions.shape == (2, 3, 128)
            assert mask.tolist() == [[True, True, False], [True, True, True]]
            assert torch.count_nonzero(state) == 0
            return _outputs()._replace(score=torch.tensor([[1.0, 7.0, 0.0], [9.0, 8.0, -1.0]]))

    model, meter = Sentinel(), metrics.ValidationMetrics()
    indices = np.arange(2)
    with pytest.raises(ValueError, match="eval"):
        net.evaluate_batch(model, table, indices, meter)
    net.evaluate_batch(model.eval(), table, indices, meter)
    result = meter.report()
    assert result["score_mae"] == 0
    assert result["current_score_mae"] == 7500
    assert result["rank_ce"] == pytest.approx((-log(0.5) - log(0.7)) / 2)

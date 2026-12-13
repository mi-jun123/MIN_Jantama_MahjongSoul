"""Falsifiable checks on the untrained M6 design. Never load or fit weights."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .controls import CONTROL_WIDTH, StateControl, control_inputs
from .feature_probe import examples
from .features import ACTION_SIZE, STATE_SIZE
from .network import MODEL_VERSION, SCORE_SCALE, START_SCORE, Prediction, ResMLP, supervised_loss


@torch.inference_mode()
def probe_forward() -> dict:
    """Check inference with synthetic tensors and an isolated CPU random stream."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(1234)
        model = ResMLP().eval()
        state = torch.randn(2, STATE_SIZE)
        actions = torch.randn(2, 3, ACTION_SIZE)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        base = model(state, actions, mask)
        reordered = [2, 0, 1]
        permuted = model(state, actions[:, reordered], mask[:, reordered])
        padded = model(state, actions.masked_fill(~mask.unsqueeze(-1), torch.nan), mask)
        policy = base.policy.softmax(-1)
        return {
            "model": MODEL_VERSION,
            "parameters": sum(p.numel() for p in model.parameters()),
            "shapes": {key: list(x.shape) for key, x in base._asdict().items()},
            "finite_on_legal": all(torch.isfinite(x[mask]).all().item() for x in base),
            "illegal_policy_mass": policy[~mask].sum().item(),
            "normalized": torch.allclose(policy.sum(-1), torch.ones(2)),
            "equivariant": all(
                torch.allclose(x[:, reordered], y) for x, y in zip(base, permuted, strict=True)
            ),
            "padding_ignored": all(torch.equal(x, y) for x, y in zip(base, padded, strict=True)),
        }


@torch.inference_mode()
def probe_unobserved() -> dict:
    """Change only unobserved outputs. This is a loss check, not a fit or forecast."""
    choice, rank, score = torch.tensor([0]), torch.tensor([2]), torch.tensor([25_000])
    cases = []
    for sign in (-1, 1):
        prediction = Prediction(
            policy=torch.zeros(1, 2, dtype=torch.float64),
            rank=torch.tensor(
                [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, sign * 8.0]]], dtype=torch.float64
            ),
            score=torch.tensor([[0.0, sign * 3.0]], dtype=torch.float64),
        )
        loss = supervised_loss(prediction, choice, rank, score)
        cases.append(
            {
                "fourth_unselected": prediction.rank[0, 1].softmax(-1)[3].item(),
                "points_unselected": START_SCORE + SCORE_SCALE * prediction.score[0, 1].item(),
                "loss": {name: x.item() for name, x in loss._asdict().items()},
            }
        )
    return {"cases": cases, "identical_loss": cases[0]["loss"] == cases[1]["loss"]}


@torch.inference_mode()
def probe_score_target() -> dict:
    """Analytic minimizer for nine targets at 0 and one at 6, Smooth L1 beta=1."""
    y = torch.tensor([0.0] * 9 + [6.0], dtype=torch.float64)
    # Near the minimum the derivative is (9 * x - 1) / 10.
    optimum, mean = 1 / 9, y.mean().item()

    def loss(x):
        return F.smooth_l1_loss(torch.full_like(y, x), y, beta=1.0).item()

    return {
        "mean_points": START_SCORE + SCORE_SCALE * mean,
        "smooth_l1_center_points": START_SCORE + SCORE_SCALE * optimum,
        "loss_at_mean": loss(mean),
        "loss_at_center": loss(optimum),
    }


@torch.inference_mode()
def probe_control() -> dict:
    """Check distinguishability of input pairs and the granularity of risk output."""
    pairs = examples()
    contrasts = {}
    for name, (left, right) in pairs.items():
        a, x, _ = control_inputs(left)
        b, y, _ = control_inputs(right)
        contrasts[name] = {
            "state_changed": not np.array_equal(a, b),
            "same_choices": np.array_equal(x, y),
        }
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(1234)
        model = StateControl().eval()
        state, moves, _ = control_inputs(pairs["riichi_timing"][0])
        s = torch.from_numpy(state[None])
        a = torch.from_numpy(moves[None])
        mask = torch.ones(a.shape[:2], dtype=torch.bool)
        original = model(s, a, mask)
        reverse = model(s, a.flip(1), mask.flip(1))
        outcome_error = max(
            (original.rank - reverse.rank).abs().max().item(),
            (original.score - reverse.score).abs().max().item(),
        )
        return {
            "state_width": CONTROL_WIDTH,
            "parameters": sum(p.numel() for p in model.parameters()),
            "synthetic_pairs": contrasts,
            "shapes": {k: list(v.shape) for k, v in original._asdict().items()},
            "policy_follows_permutation": torch.allclose(original.policy.flip(1), reverse.policy),
            "max_outcome_order_error": outcome_error,
            "state_outcomes_invariant": outcome_error <= torch.finfo(original.rank.dtype).eps,
        }

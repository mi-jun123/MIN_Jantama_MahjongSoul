"""Offline M6 pilot. Inputs are only the current visible state and legal choices."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .features import ACTION_SIZE, STATE_SIZE

if TYPE_CHECKING:
    import numpy as np

    from .metrics import ValidationMetrics
    from .pilot_data import Samples

MODEL_VERSION = "resmlp-v1"
START_SCORE = 25_000
SCORE_SCALE = 10_000
RANK_WEIGHT = 0.5
SCORE_WEIGHT = 0.2


def checked_rows(policy: Tensor, choice: Tensor) -> Tensor:
    if policy.ndim != 2 or not policy.numel():
        raise ValueError("动作分数必须是非空矩阵")
    if choice.shape != (len(policy),) or choice.dtype != torch.long:
        raise ValueError("动作下标应为一维整数张量")
    if torch.any((choice < 0) | (choice >= policy.size(1))):
        raise ValueError("动作下标越界")
    rows = torch.arange(len(policy), device=policy.device)
    if not torch.isfinite(policy[rows, choice]).all():
        raise ValueError("实际选择必须是合法动作")
    return rows


class Prediction(NamedTuple):
    policy: Tensor  # [B, K], invalid entries are -inf
    rank: Tensor  # [B, K, 4], logits ordered first to fourth
    score: Tensor  # [B, K], Smooth L1 location of net points in units of 10,000

    def selected(self, choice: Tensor) -> tuple[Tensor, Tensor]:
        """Return outcome predictions only for the recorded action."""
        rows = checked_rows(self.policy, choice)
        if self.rank.shape != (*self.policy.shape, 4) or self.score.shape != self.policy.shape:
            raise ValueError("候选、顺位和点数的形状不匹配")
        return self.rank[rows, choice], self.score[rows, choice]


class Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.branch(x)


def state_encoder(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, 128), nn.SiLU(), Residual(128), Residual(128), nn.LayerNorm(128)
    )


def checked_actions(state: Tensor, actions: Tensor, mask: Tensor, width: int) -> Tensor:
    if (
        state.ndim != 2
        or state.size(0) == 0
        or state.size(1) != width
        or actions.ndim != 3
        or actions.shape[0] != len(state)
        or actions.size(2) != ACTION_SIZE
        or mask.shape != actions.shape[:2]
        or mask.dtype != torch.bool
        or not mask.any(dim=1).all()
    ):
        raise ValueError("局面、合法动作与掩码不匹配或没有合法动作")
    valid = actions.masked_fill(~mask.unsqueeze(-1), 0.0)
    if not torch.isfinite(state).all() or not torch.isfinite(valid).all():
        raise ValueError("局面和合法动作特征必须有限")
    return valid


class ResMLP(nn.Module):
    """Untrained action-conditional reference. Never rerank by unobserved outcomes."""

    def __init__(self):
        super().__init__()
        self.state_encoder = state_encoder(STATE_SIZE)
        self.action_encoder = nn.Sequential(nn.Linear(ACTION_SIZE, 64), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(128 + 64, 64), nn.SiLU(), Residual(64))
        self.policy_head = nn.Linear(64, 1)
        self.rank_head = nn.Linear(64, 4)
        self.score_head = nn.Linear(64, 1)

    def forward(self, state: Tensor, actions: Tensor, mask: Tensor) -> Prediction:
        valid_actions = checked_actions(state, actions, mask, STATE_SIZE)
        h = self.state_encoder(state).unsqueeze(1).expand(-1, actions.size(1), -1)
        a = self.action_encoder(valid_actions)
        z = self.fuse(torch.cat((h, a), dim=-1))
        logits = self.policy_head(z).squeeze(-1).masked_fill(~mask, -torch.inf)
        ranks = self.rank_head(z).masked_fill(~mask.unsqueeze(-1), 0.0)
        scores = self.score_head(z).squeeze(-1).masked_fill(~mask, 0.0)
        return Prediction(logits, ranks, scores)


class Loss(NamedTuple):
    total: Tensor
    policy: Tensor
    rank: Tensor
    score: Tensor


def supervised_loss(pred: Prediction, choice: Tensor, rank: Tensor, score: Tensor) -> Loss:
    """Behavior cloning plus factual outcomes. Do not invent counterfactual labels."""
    rank_logits, net_score = pred.selected(choice)
    return _outcome_loss(pred.policy, rank_logits, net_score, choice, rank, score)


def _outcome_loss(
    policy: Tensor, rank_logits: Tensor, net_score: Tensor, choice: Tensor, rank: Tensor, score: Tensor
) -> Loss:
    """One checked action, one observed outcome per row. No broadcasting targets."""
    if rank_logits.shape != (len(policy), 4) or net_score.shape != choice.shape:
        raise ValueError("每条记录需要四个顺位分数和一个点数读数")
    if rank.shape != choice.shape or rank.dtype != torch.long or torch.any((rank < 1) | (rank > 4)):
        raise ValueError("终局顺位应为 1 到 4 的整数")
    if (
        score.shape != choice.shape
        or score.dtype == torch.bool
        or score.is_complex()
        or not torch.isfinite(score).all()
    ):
        raise ValueError("终局点数无效")
    policy_loss = F.cross_entropy(policy, choice)
    rank_loss = F.cross_entropy(rank_logits, rank - 1)
    target = (score.to(net_score.dtype) - START_SCORE) / SCORE_SCALE
    score_loss = F.smooth_l1_loss(net_score, target, beta=1.0)
    total = policy_loss + RANK_WEIGHT * rank_loss + SCORE_WEIGHT * score_loss
    if not torch.isfinite(total):
        raise ValueError("监督损失出现非有限值")
    return Loss(total, policy_loss, rank_loss, score_loss)


@torch.inference_mode()
def evaluate_batch(
    model: ResMLP, samples: Samples, indices: np.ndarray, metrics: ValidationMetrics
) -> None:
    """Report factual predictions in absolute points. Labels stay outside forward()."""
    if model.training:
        raise ValueError("验证前请切换到 eval 模式")
    state, actions, mask, choice, rank, points = samples.batch(indices)
    param = next(model.parameters())
    prediction = model(
        torch.as_tensor(state, device=param.device, dtype=param.dtype),
        torch.as_tensor(actions, device=param.device, dtype=param.dtype),
        torch.as_tensor(mask, device=param.device),
    )
    rank_logits, net = prediction.selected(torch.as_tensor(choice, device=param.device))
    absolute = START_SCORE + SCORE_SCALE * net.cpu().double().numpy()
    metrics.update(
        policy=prediction.policy.cpu().numpy(),
        rank=rank_logits.cpu().numpy(),
        score=absolute,
        choice=choice,
        target_rank=rank,
        target_score=points,
        mask=mask,
        current_score=samples.current_score[indices],
    )

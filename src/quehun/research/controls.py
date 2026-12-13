"""Isolated, untrained controls for the M6 review. Never read the v1 cache as this format."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from ..analysis import KINDS
from ..game import SeatObservation
from .action_probe import ActionGroups, group_actions
from .dataset import visible_input
from .features import ACTION_SIZE, ACTION_TYPES, STATE_SIZE, encode
from .network import Loss, Residual, _outcome_loss, checked_actions, checked_rows, state_encoder
from .timing_probe import passed_faces

_MELDS = ("chi", "pon", "daiminkan", "ankan", "kakan")
_RED = ("5mr", "5pr", "5sr")
# Per-seat declarations, red melds, meld types, available action types and
# separate pass evidence per threat, with an explicit availability bit.
CONTROL_WIDTH = STATE_SIZE + 4 + 4 * 3 + 4 * 5 + len(ACTION_TYPES) + 1 + 3 * 34


def control_inputs(
    state: dict, *, observation: SeatObservation | None = None
) -> tuple[np.ndarray, np.ndarray, ActionGroups]:
    """Produce a small comparison input. No target or future event can select a group."""
    base, raw = encode(state)
    groups = group_actions(state)
    legal = raw[list(groups.representatives)]
    legal[:, 102] = 0  # physical slot must not decide the class
    declarations = np.zeros(4, np.float32)
    red = np.zeros((4, 3), np.float32)
    kinds = np.zeros((4, 5), np.float32)
    for seat, (river, melds) in enumerate(zip(state["rivers"], state["melds"], strict=True)):
        declarations[seat] = next((i / 70 for i, d in enumerate(river, 1) if d["riichi"]), 0)
        for group in melds:
            kinds[seat, _MELDS.index(group["type"])] += 0.25
            for tile in group["tiles"]:
                if tile in _RED:
                    red[seat, _RED.index(tile)] = 1
    offered = legal[:, 68 : 68 + len(ACTION_TYPES)].max(axis=0)
    timing = np.zeros(1 + 3 * 34, np.float32)
    if observation is not None:
        if visible_input(observation) != state:
            raise ValueError("补充时序与当前可见输入不匹配")
        # Never treat the still-contested discard in a response as passed.
        if any(a["type"] == "dahai" for a in state["actions"]):
            timing[0] = 1
            for i, reached in enumerate(state["riichi_accepted"][1:]):
                if reached:
                    actor = (state["seat"] + i + 1) % 4
                    for face in passed_faces(observation, actor):
                        timing[1 + 34 * i + KINDS[face]] = 1
    extra = (declarations, red.ravel(), kinds.ravel(), offered, timing)
    return np.concatenate((base, *extra)), legal, groups


class StatePrediction(NamedTuple):
    policy: Tensor  # [B, K], distinct legal choices
    rank: Tensor  # [B, 4], one terminal rank distribution per observation
    score: Tensor  # [B], one robust point estimate per observation


def control_loss(pred: StatePrediction, group_choice: Tensor, rank: Tensor, score: Tensor) -> Loss:
    """The grouped label indexes only the policy. State outcomes have no candidate axis."""
    checked_rows(pred.policy, group_choice)
    return _outcome_loss(pred.policy, pred.rank, pred.score, group_choice, rank, score)


class StateControl(nn.Module):
    """Structural comparison only. It cannot expose action-specific outcome rankings."""

    def __init__(self):
        super().__init__()
        self.state = state_encoder(CONTROL_WIDTH)
        self.action = nn.Sequential(nn.Linear(ACTION_SIZE, 64), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), Residual(128))
        self.policy = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), Residual(64), nn.Linear(64, 1))
        self.rank = nn.Linear(128, 4)
        self.score = nn.Linear(128, 1)

    def forward(self, state: Tensor, actions: Tensor, mask: Tensor) -> StatePrediction:
        legal = checked_actions(state, actions, mask, CONTROL_WIDTH)
        moves = self.action(legal).masked_fill(~mask.unsqueeze(-1), 0.0)
        # In this small CPU comparison, accumulate in double precision to avoid
        # float32 reduction order becoming a spurious action-order signal.
        pooled = (moves.sum(dim=1, dtype=torch.float64) / mask.sum(dim=1, keepdim=True)).to(moves.dtype)
        context = self.context(torch.cat((self.state(state), pooled), dim=-1))
        shared = context.unsqueeze(1).expand(-1, moves.size(1), -1)
        logits = self.policy(torch.cat((shared, moves), dim=-1)).squeeze(-1)
        return StatePrediction(
            logits.masked_fill(~mask, -torch.inf), self.rank(context), self.score(context).squeeze(-1)
        )

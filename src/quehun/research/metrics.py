"""Decision-weighted validation on observed choices and their terminal outcomes.

These diagnostics describe recorded play. Decisions within a match are correlated,
and no outcome is imputed for an action that was not played.
"""

from __future__ import annotations

from math import log

import numpy as np


def _log_probs(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class ValidationMetrics:
    """Accumulate sums and ten calibration bins without retaining individual rows."""

    def __init__(self):
        self._count = 0
        self._sums: dict[str, float] = {}
        self._bin_errors = np.zeros(10, dtype=np.float64)

    def update(self, *, policy, rank, score, choice, target_rank, target_score, mask, current_score):
        """Accept policy logits [B,K], legal mask, chosen rank logits [B,4] and vectors.

        A true mask means legal. Choices are zero-based indices, ranks are 1 to 4,
        and all three score vectors use points on the original table scale.
        """
        vectors = (choice, target_rank, score, target_score, current_score)
        if any(not isinstance(x, np.ndarray) for x in (policy, rank, mask, *vectors)):
            raise ValueError("验证输入必须为 NumPy 数组")
        if policy.ndim != 2 or not policy.size or mask.shape != policy.shape or mask.dtype != np.bool_:
            raise ValueError("动作分数和布尔掩码应为同形状的非空矩阵")
        n, width = policy.shape
        if rank.shape != (n, 4) or any(x.shape != (n,) for x in vectors):
            raise ValueError("顺位分数或标签形状与批次不符")
        if choice.dtype.kind not in "iu" or target_rank.dtype.kind not in "iu":
            raise ValueError("动作位置和终局顺位必须是整数")
        rows = np.arange(n)
        if np.any((choice < 0) | (choice >= width)) or not mask[rows, choice].all():
            raise ValueError("记录动作越界或不合法")
        if np.any((target_rank < 1) | (target_rank > 4)):
            raise ValueError("终局顺位应为 1 到 4")
        values = (rank, score, target_score, current_score)
        if any(x.dtype.kind not in "fiu" for x in (policy, *values)):
            raise ValueError("模型输出和点数应为实数")
        if not np.all(np.isfinite(policy) | (~mask & np.isneginf(policy))):
            raise ValueError("只有被遮罩的动作分数可以是负无穷")
        if any(not np.isfinite(x).all() for x in values):
            raise ValueError("顺位分数和点数必须有限")

        legal = mask.sum(axis=1)
        # Compare original logits before normalization can round distinct scores
        # to a tie. The minimum supplies a valid reduction initial for integers too.
        peak = policy.max(axis=1, keepdims=True, where=mask, initial=policy.min())
        best = mask & (policy == peak)
        multiplicity = best.sum(axis=1)
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                policy_log = _log_probs(np.where(mask, policy.astype(np.float64), -np.inf))
                rank_log = _log_probs(rank.astype(np.float64))
                fourth = np.exp(rank_log[:, 3])
                observed = (target_rank == 4).astype(np.float64)
                error = fourth - observed
                points = target_score.astype(np.float64)
                totals = {
                    "policy_top1": np.count_nonzero(best.argmax(axis=1) == choice),
                    "policy_top1_tie_aware": (best[rows, choice] / multiplicity).sum(),
                    "policy_tie_rate": np.count_nonzero(multiplicity > 1),
                    "policy_ce": -policy_log[rows, choice].sum(),
                    "uniform_policy_top1": (1 / legal).sum(),
                    "uniform_policy_ce": np.log(legal).sum(),
                    "rank_ce": -rank_log[rows, target_rank - 1].sum(),
                    "fourth_brier": np.square(error).sum(),
                    "constant_fourth_brier": np.square(0.25 - observed).sum(),
                    "fourth_observed": observed.sum(),
                    "fourth_predicted": fourth.sum(),
                    "score_mae": np.abs(score - points).sum(),
                    "current_score_mae": np.abs(current_score - points).sum(),
                }
        except FloatingPointError as exc:
            raise ValueError("验证指标计算溢出") from exc
        sums = {k: self._sums.get(k, 0.0) + float(v) for k, v in totals.items()}
        if not all(np.isfinite(v) for v in sums.values()):
            raise ValueError("验证指标累计溢出")
        # For each bin, count * (mean prediction - observed fraction) equals
        # the sum of signed errors. Take absolute values only after all batches.
        bins = np.minimum((10 * fourth).astype(np.intp), 9)
        self._bin_errors += np.bincount(bins, weights=error, minlength=10)
        self._sums = sums
        self._count += n

    def report(self) -> dict[str, float | int]:
        """Return per-decision averages. Cross-entropies use natural logarithms."""
        if not self._count:
            raise ValueError("没有可用于验证的决策")
        return {
            "decisions": self._count,
            **{key: total / self._count for key, total in self._sums.items()},
            "uniform_rank_ce": log(4),
            "fourth_ece": float(np.abs(self._bin_errors).sum()) / self._count,
        }

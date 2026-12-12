"""Versioned, local estimates of rank points. No rating data enters the rules engine."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class RankProfile:
    name: str
    place_points: tuple[int, int, int, int]
    start: int = 25_000

    def points(self, scores: Sequence[int], seat: int) -> int:
        """Use original seat order to break ties. Caller supplies finalized totals, including deposits."""
        if len(scores) != len(self.place_points) or not 0 <= seat < len(scores):
            raise ValueError("段位结算需要有效的四家终局分数与座位")
        position = sorted(range(len(scores)), key=lambda s: (-scores[s], s)).index(seat)
        # Integer ceiling works on either side of 25,000. Round each outcome *before* averaging.
        return self.place_points[position] + (scores[seat] - self.start + 999) // 1000

    def expected(self, probabilities: Sequence[float], mean_score_bonus: float) -> float:
        """For calibrated estimates only. Never pass action logits or Q scores here."""
        if (
            len(probabilities) != len(self.place_points)
            or any(not 0 <= p <= 1 for p in probabilities)
            or not isclose(sum(probabilities), 1.0, abs_tol=1e-6)
        ):
            raise ValueError("需要四个合计为 1 的顺位概率")
        return mean_score_bonus + sum(
            p * pt for p, pt in zip(probabilities, self.place_points, strict=True)
        )


# Estimates for the gold-room four-player hanchan profile only. See docs/strategy.md.
GOLD_SOUTH = {
    (rank, stars): RankProfile(f"{rank}{stars} · 金南", (95, 45, -5, fourth))
    for rank, penalties in {"雀杰": (-95, -115, -135), "雀豪": (-180, -195, -210)}.items()
    for stars, fourth in enumerate(penalties, 1)
}

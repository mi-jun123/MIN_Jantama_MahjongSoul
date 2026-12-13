"""Offline comparison of physical and distinct discard choices. No model required."""

from typing import NamedTuple

import numpy as np


class ActionGroups(NamedTuple):
    raw_to_group: tuple[int, ...]
    members: tuple[tuple[int, ...], ...]

    @property
    def representatives(self) -> tuple[int, ...]:
        """First original legal-action index in each group, in encounter order."""
        return tuple(group[0] for group in self.members)

    def logmeanexp(self, scores) -> np.ndarray:
        """Aggregate one unpadded logit per legal row without a copy-count bonus."""
        raw = np.asarray(scores)
        if raw.shape != (len(self.raw_to_group),) or raw.dtype.kind not in "fiu":
            raise ValueError("每个原始合法动作需要一个实数分数")
        raw = raw.astype(np.float64, copy=False)
        if not np.isfinite(raw).all():
            raise ValueError("合法动作分数必须有限")
        pooled = raw[list(self.representatives)]
        for i, group in enumerate(self.members):
            if len(group) > 1:
                values = raw[list(group)]
                peak = values.max()
                with np.errstate(over="ignore", under="ignore"):
                    pooled[i] = peak + np.log(np.exp(values - peak).mean())
        return pooled


def group_actions(state: dict) -> ActionGroups:
    """Read only visible_input's legal rows. Merge exact same-face hand discards only."""
    groups: list[list[int]] = []
    hand: dict[str, int] = {}
    mapping = []
    for i, action in enumerate(state["actions"]):
        group = len(groups)
        if action["type"] == "dahai" and action["tsumogiri"] is False:
            group = hand.setdefault(action["tile"], group)
        if group == len(groups):
            groups.append([])
        groups[group].append(i)
        mapping.append(group)
    if not groups:
        raise ValueError("缺少合法动作")
    return ActionGroups(tuple(mapping), tuple(map(tuple, groups)))


def probe_aliases() -> dict:
    """Compare zero-logit priors for two hand copies of 2m and one of 9m."""
    tiles = ["2m", "2m", "9m"]
    actions = [
        {"type": "dahai", "tile": t, "consumed": [], "slot": i, "tsumogiri": False}
        for i, t in enumerate(tiles)
    ]
    groups = group_actions({"actions": actions})
    logits = np.zeros(len(actions))

    def softmax(values):
        weights = np.exp(values - values.max())
        return weights / weights.sum()

    raw = softmax(logits)
    return {
        "tiles": tiles,
        "logits": logits.tolist(),
        "raw_to_group": list(groups.raw_to_group),
        "representatives": list(groups.representatives),
        "group_tiles": [tiles[i] for i in groups.representatives],
        "group_probabilities_before": np.bincount(groups.raw_to_group, weights=raw).tolist(),
        "group_probabilities_after": softmax(groups.logmeanexp(logits)).tolist(),
    }

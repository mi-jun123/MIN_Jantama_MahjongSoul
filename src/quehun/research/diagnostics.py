"""Descriptive statistics of recorded training choices, without fitting a model."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median

from . import dataset
from .lineups import MIXED, lineup
from .pace import LowImpact

_ACTION_TYPES = (
    "chi",
    "pon",
    "reach",
    "ankan",
    "kakan",
    "daiminkan",
    "ron",
    "tsumo",
    "ryukyoku",
    "none",
    "dahai",
)


class _Baseline:
    def __init__(self):
        self.n = self.fourths = self.absolute_error = 0
        self.seeds = set()

    def add(self, seed: int, fourth: bool, error: int):
        self.n += 1
        self.fourths += fourth
        self.absolute_error += error
        self.seeds.add(seed)

    def report(self):
        # The constant p=0.25 incurs 1/16 for a non-fourth, 9/16 for a fourth.
        return {
            "decisions": self.n,
            "unique_seeds": len(self.seeds),
            "fourth_decisions": self.fourths,
            "decision_fourth_rate": self.fourths / self.n,
            "current_score_mae": self.absolute_error / self.n,
            "constant_fourth_brier": (self.n + 8 * self.fourths) / (16 * self.n),
        }


def _distribution(values):
    """Counts of non-forced decisions. Percentiles use the nearest-rank rule."""
    ordered = sorted(values)
    n = len(ordered)
    return {
        "min": ordered[0],
        "p10": ordered[(n - 1) // 10],
        "median": median(ordered),
        "mean": sum(ordered) / n,
        "p90": ordered[(9 * n - 1) // 10],
        "max": ordered[-1],
    }


def _current_rank(state):
    # Scores are viewer-relative. Ties are resolved by absolute initial seat.
    seat, scores = state["seat"], state["scores"]
    return 1 + sum(
        value > scores[0] or (value == scores[0] and (seat + i) % 4 < seat)
        for i, value in enumerate(scores[1:], 1)
    )


def _stage(state):
    if state["round_wind"] == "E":
        return "east"
    if state["round_wind"] == "S" and state["kyoku"] < 4:
        return "south_1_to_3"
    return "south_4_or_later"


def inspect_demonstrations(
    root: Path | str, *, policies=("mortal",), pace: LowImpact | None = None
) -> dict:
    """Read only checked train files. Count all physical candidates, one label per row.

    All decision statistics select Mortal seats only. Game lengths count all seats.
    First legal index and lowest hand slot are separate tie-breaking conventions.
    An offered action type counts once per window, regardless of how many variants
    occur. Effective groups merge only same-code discards from the existing hand.
    """
    if not isinstance(policies, (tuple, list)) or not policies:
        raise ValueError("至少指定一个示范来源")
    if any(p not in ("mortal", *MIXED) for p in policies) or len(set(policies)) != len(policies):
        raise ValueError("示范来源必须是互不重复的 mortal 或 mix0 至 mix3")
    root = Path(root).resolve()
    train = root / "train"
    if train.resolve() != train:
        raise ValueError("训练分区不能是链接")

    overall = _Baseline()
    ranks, stages, threats = (defaultdict(_Baseline) for _ in range(3))
    game_lengths, seat_lengths = [], []
    seat_fourths = legal_actions = discard_choices = duplicates = 0
    chosen_duplicates = first_index = lowest_slot = 0
    by_type = {kind: {"offered": 0, "chosen": 0} for kind in _ACTION_TYPES}
    coverage = {kind: {"offered": set(), "chosen": set()} for kind in _ACTION_TYPES}
    sources = {}
    effective_groups = single_group = 0
    for policy in sorted(policies):
        if pace:
            pace.checkpoint()
        if any(p.resolve() != p for p in train.glob(f"{policy}-*.json.gz")):
            raise ValueError("训练场次不能是链接")
        before = len(game_lengths)
        digest = hashlib.sha256()
        for game in dataset.iter_games(root, "train", policy=policy):
            digest.update(bytes.fromhex(game["sha256"]))
            seed = game["meta"]["seed"]
            roles = lineup(policy, seed)
            game_lengths.append(len(game["samples"]))
            outcomes = {}
            for row in game["samples"]:
                state, label = row["input"], row["label"]
                seat = state["seat"]
                if roles[seat] != "mortal":
                    continue
                fourth = label["rank"] == 4
                outcomes[seat] = fourth
                error = abs(label["score"] - state["scores"][0])
                overall.add(seed, fourth, error)
                ranks[str(_current_rank(state))].add(seed, fourth, error)
                stages[_stage(state)].add(seed, fourth, error)
                threats[str(sum(state["riichi"][1:]))].add(seed, fourth, error)

                actions = state["actions"]
                legal_actions += len(actions)
                kinds, tiles, hand = set(), set(), {}
                for index, action in enumerate(actions):
                    kinds.add(action["type"])
                    if action["type"] == "dahai":
                        tile = action["tile"]  # retain the red-five suffix
                        tiles.add(tile)
                        if not action["tsumogiri"]:
                            hand.setdefault(tile, []).append(index)
                choice = label["action"]
                for kind in kinds:
                    by_type[kind]["offered"] += 1
                    coverage[kind]["offered"].add(seed)
                selected = actions[choice]["type"]
                by_type[selected]["chosen"] += 1
                coverage[selected]["chosen"].add(seed)

                discard_choices += len(tiles) >= 2
                groups = len(actions) - sum(len(indices) - 1 for indices in hand.values())
                effective_groups += groups
                single_group += groups == 1
                duplicates += groups < len(actions)
                group = hand.get(actions[choice]["tile"], ())
                if len(group) > 1 and choice in group:
                    chosen_duplicates += 1
                    first_index += choice == group[0]
                    lowest_slot += actions[choice]["slot"] == min(actions[i]["slot"] for i in group)
            seat_lengths.extend(game["meta"]["decisions"][seat] for seat in outcomes)
            seat_fourths += sum(outcomes.values())
            if pace:
                pace.checkpoint()
        if len(game_lengths) == before:
            raise ValueError(f"训练分区缺少 {policy} 场次")
        sources[policy] = digest.hexdigest()

    def strata(groups):
        return {key: bucket.report() for key, bucket in sorted(groups.items())}

    return {
        **overall.report(),
        "games": len(game_lengths),
        "game_seats": len(seat_lengths),
        "legal_actions": legal_actions,
        "observed_action_fraction": overall.n / legal_actions,
        "source_sha256": sources,
        "by_action_type": by_type,
        "seeds_by_action_type": {
            k: {field: len(ids) for field, ids in fields.items()} for k, fields in coverage.items()
        },
        "effective_action_groups": effective_groups,
        "single_group_decisions": single_group,
        "multi_group_decisions": overall.n - single_group,
        "discard_choices": discard_choices,
        "duplicate_hand_discard_decisions": duplicates,
        "chosen_duplicate_hand_discards": chosen_duplicates,
        "chosen_first_legal_index": first_index,
        "chosen_lowest_hand_slot": lowest_slot,
        "seat_fourth_rate": seat_fourths / len(seat_lengths),
        "decisions_per_game": _distribution(game_lengths),
        "decisions_per_seat": _distribution(seat_lengths),
        "by_current_rank": strata(ranks),
        "by_stage": strata(stages),
        "by_riichi_opponents": strata(threats),
    }

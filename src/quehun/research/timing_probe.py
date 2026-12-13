"""Compare river-only and time-ordered safety evidence at verified discard windows.

Each accepted opponent has a separate cutoff. Only previous discards from other
seats after that cutoff extend the opponent's own river. Red and ordinary fives
share safety evidence. This measures omitted evidence, not actual deal-in risk.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from ..game import SeatObservation
from . import audit, dataset
from .pace import LowImpact

_KEYS = ("eligible", "missing_candidate", "new_all_safe", "chosen_missing", "red_only")


def passed_faces(obs: SeatObservation, actor: int) -> set[str]:
    """Use at a discard decision, after all earlier discard responses resolved."""
    passed = set()
    for event in reversed(obs.events):
        if event["type"] == "reach_accepted" and event["actor"] == actor:
            return passed
        if event["type"] == "start_kyoku":
            break
        if event["type"] == "dahai" and event["actor"] != actor:
            passed.add(event["pai"][:2])
    raise ValueError("本局公开记录中缺少立直成立事件")


def _window(obs: SeatObservation, state: dict, choice: int) -> set[str]:
    opponents = [i for i in (1, 2, 3) if state["riichi_accepted"][i]]
    if not opponents:
        return set()
    codes = {a["tile"] for a in state["actions"] if a["type"] == "dahai"}
    if len(codes) < 2:
        return set()
    faces = {t[:2] for t in codes}
    flags = {"eligible"}
    if len(faces) == 1:
        flags.add("red_only")
    before, after = faces.copy(), faces.copy()
    missing = set()
    for relative in opponents:
        actor = (state["seat"] + relative) % 4
        own = {d["tile"][:2] for d in state["rivers"][relative]}
        passed = passed_faces(obs, actor)
        before &= own
        after &= own | passed
        missing |= (passed - own) & faces
    if missing:
        flags.add("missing_candidate")
    if not before and after:
        flags.add("new_all_safe")
    chosen = state["actions"][choice]
    if chosen["type"] == "dahai" and chosen["tile"][:2] in missing:
        flags.add("chosen_missing")
    return flags


def _count_game(game: dict, pace: LowImpact | None) -> Counter:
    counts = Counter()

    def observe(obs, state, choice):
        counts.update(_window(obs, state, choice))

    audit._replay(game, pace, observer=observe)
    return counts


def inspect_timing(root: Path | str, *, pace: LowImpact | None = None) -> dict:
    """Count windows and games with at least one occurrence of each event.

    eligible requires two distinct discard codes and an accepted opponent.
    red_only counts windows differing only by a red five. missing_candidate
    covers any added candidate/opponent evidence. new_all_safe means the first
    option covered against every accepted opponent, and chosen_missing means
    added evidence for the recorded discard against at least one opponent.
    """
    windows, games_with = Counter(), Counter()
    digest = hashlib.sha256()
    games = samples = 0
    planned = sum(1 for _ in (Path(root) / "train").glob("mortal-*.json.gz")) if pace else 0
    for game in dataset.iter_games(root, "train", policy="mortal"):
        if game["meta"]["split"] != "train" or game["meta"]["policy"] != "mortal":
            raise ValueError("仅可检查四家 Mortal 训练场次")
        counts = _count_game(game, pace)
        windows.update(counts)
        games_with.update(counts.keys())
        games += 1
        samples += len(game["samples"])
        digest.update(bytes.fromhex(game["sha256"]))
        if pace:
            pace.checkpoint()
            pace.progress(games, planned)
    if not games:
        raise ValueError("缺少四家 Mortal 训练场次")
    return {
        "games": games,
        "samples": samples,
        "source_sha256": digest.hexdigest(),
        "windows": {k: windows[k] for k in _KEYS},
        "games_with": {k: games_with[k] for k in _KEYS},
    }

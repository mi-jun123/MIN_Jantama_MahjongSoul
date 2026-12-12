"""Check post-chi/pon discards against local four-player RiichiEnv observations.

Each seed samples the first 145 environment steps by default.
The sidebar receives only this seat's concealed tiles, its pre-call hand,
its own melds, public indicators and discards still in the rivers. Unseen
counts are upper bounds for that input. The remaining wall stays hidden.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

from riichienv import ActionType as T
from riichienv import GameRule, RiichiEnv, calculate_shanten

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.context import TableContext  # noqa: E402
from quehun.game import tile  # noqa: E402
from quehun.hand import analyze_hand  # noqa: E402


def _check_call(obs, previous: list[str], legal: set[str]) -> int:
    seat = obs.player_id
    melds = obs.melds
    exposed = [t for group in melds[seat] for t in group.tiles]
    # The engine retains called discards in rivers. The screen does not.
    claimed = {group.called_tile for groups in melds for group in groups if group.opened}
    discards = obs.discards
    rivers = [[t for t in discards[(seat + offset) % 4] if t not in claimed] for offset in range(4)]
    table = TableContext(
        indicators=[tile(t) for t in obs.dora_indicators],
        rivers=[[tile(t) for t in row] for row in rivers],
        melds=[tile(t) for t in exposed],
    )
    hand = [tile(t) for t in obs.hand]
    result = analyze_hand(hand, previous=previous, context=table)
    if not result["context_used"] or result["status"] != "ready":
        raise ValueError(f"未采用有效桌况或未返回舍牌建议：{result['note']}")
    allowed = {t for t in hand if t[:2] not in result["call_limits"]}
    if allowed != legal:
        raise ValueError(f"可打牌不符，差异 {sorted(allowed ^ legal)}")
    candidates = result["candidates"]
    faces = {c["tile"] for c in candidates}
    if not faces <= legal or len(faces) != len(candidates) or len(faces) != min(3, len(legal)):
        raise ValueError("候选牌非法、重复或数量不足")

    # Enumerate physical copies independently of the sidebar inventory.
    seen = set(obs.hand) | set(obs.dora_indicators) | set(exposed)
    for row in rivers:
        seen.update(row)
    for candidate in candidates:
        index = candidate["index"]
        after = list(obs.hand)
        if not 0 <= index < len(after) or tile(after.pop(index)) != candidate["tile"]:
            raise ValueError("候选下标与手牌不符")
        shanten = calculate_shanten(after)
        expected = Counter(
            tile(t)[:2] for t in range(136) if t not in seen and calculate_shanten([*after, t]) < shanten
        )
        actual = [(item["tile"], item["count"]) for item in candidate["improvements"]]
        if (
            shanten != candidate["shanten"]
            or expected.total() != candidate["ukeire"]
            or sorted(expected.items()) != sorted(actual)
        ):
            raise ValueError(f"打 {candidate['tile']} 后的向听数或进张不符")
    return len(candidates)


def benchmark(first_seed: int = 0, seeds: int = 150, steps: int = 145) -> dict:
    if first_seed < 0 or seeds < 1 or first_seed + seeds > 2**64 or steps < 1:
        raise ValueError("请给出有效的 64 位无符号种子范围和正数步数")
    counts = dict(chi=0, pon=0, candidates=0, multiple=0, red=0, quad=0)
    for seed in range(first_seed, first_seed + seeds):
        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_mjsoul(), validate_actions=True)
        observations = env.reset(seed=seed)
        rng = Random(seed)
        previous = {}
        for step in range(steps):
            if not observations or env.done():
                break
            choices = {}
            for seat, obs in sorted(observations.items()):
                moves = sorted(
                    obs.legal_actions(), key=lambda a: (int(a.action_type), a.tile or 0, a.consume_tiles)
                )
                discards = [a for a in moves if a.action_type == T.DISCARD]
                last = obs.events[-1]
                if last.get("actor") == seat and last["type"] in ("chi", "pon"):
                    try:
                        legal = {tile(a.tile) for a in discards}
                        counts["candidates"] += _check_call(obs, previous[seat], legal)
                    except Exception as exc:
                        raise RuntimeError(f"seed={seed}, step={step}, seat={seat}: {exc}") from exc
                    own = obs.melds[seat]
                    counts[last["type"]] += 1
                    counts["multiple"] += len(own) > 1
                    counts["red"] += any(tile(t).endswith("r") for group in own for t in group.tiles)
                    counts["quad"] += any(len(group.tiles) == 4 for group in own)
                # Force frequent calls. This sampling policy never uses the recommendation.
                kans = [a for a in moves if a.action_type in (T.ANKAN, T.KAKAN, T.DAIMINKAN)]
                calls = [a for a in moves if a.action_type in (T.CHI, T.PON)]
                choices[seat] = rng.choice(kans or calls or discards or moves)
                previous[seat] = [tile(t) for t in obs.hand]
            observations = env.step(choices)
    return {
        "first_seed": first_seed,
        "seeds": seeds,
        "max_steps_per_seed": steps,
        "calls": counts["chi"] + counts["pon"],
        **counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=150)
    parser.add_argument("--steps", type=int, default=145, help="Maximum environment steps per seed")
    args = parser.parse_args()
    try:
        print(json.dumps(benchmark(args.first_seed, args.seeds, args.steps), indent=2))
    except ValueError as exc:
        parser.error(str(exc))

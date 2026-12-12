"""Exercise every decision in complete local hanchan, including forced choices."""

import argparse
import json
import random
import sys
from collections import Counter
from math import ceil, isfinite
from pathlib import Path
from time import perf_counter

from riichienv import ActionType, GameRule, RiichiEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.game import SeatObservation  # noqa: E402
from quehun.mortal import MortalPolicy  # noqa: E402
from quehun.mortal.policy import _action_index  # noqa: E402

CALL_PRIORITY = (
    ActionType.RON,
    ActionType.TSUMO,
    ActionType.KYUSHU_KYUHAI,
    ActionType.RIICHI,
    ActionType.ANKAN,
    ActionType.KAKAN,
    ActionType.DAIMINKAN,
    ActionType.PON,
    ActionType.CHI,
)


def _stress_choice(actions, rng):
    # Native collections can vary in iteration order. Give equal seeds the
    # same call precedence and consume randomness only for forced discards.
    ordered = sorted(actions, key=lambda a: (a.tile if a.tile is not None else -1, a.consume_tiles))
    for kind in CALL_PRIORITY:
        for action in ordered:
            if action.action_type == kind:
                return action
    return rng.choice(ordered)


def benchmark(first_seed: int, games: int, *, encoder_only: bool = False) -> dict:
    policy = MortalPolicy()
    rng = random.Random(104)
    latency = []
    kinds = Counter()
    for seed in range(first_seed, first_seed + games):
        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_mjsoul(), validate_actions=True)
        histories = [[] for _ in range(4)]
        observations = env.reset(seed=seed)
        while not env.done():
            moves = {}
            for seat, raw in sorted(observations.items()):
                for event in raw.events:
                    if event["type"] == "start_kyoku":
                        histories[seat] = [{"type": "start_game"}]
                    histories[seat].append(event)
                obs = SeatObservation(raw, histories[seat])
                actions = obs.legal_actions()
                start = perf_counter()
                try:
                    if encoder_only:
                        # Stress calls that a strong model rarely chooses.
                        state = policy._encode_state(obs)
                        _, mask = state.encode_obs(3, False)
                        if not all(mask[_action_index(a)] for a in actions):
                            raise RuntimeError("Model mask excludes a legal move")
                        chosen = _stress_choice(actions, rng)
                    else:
                        ranked = policy.rank(obs)
                        if policy.tenpai(obs) is None:
                            raise RuntimeError("Install both models with python scripts/setup_model.py")
                        if sorted(i for i, _ in ranked) != list(range(len(actions))) or not all(
                            isfinite(q) for _, q in ranked
                        ):
                            raise RuntimeError("Invalid decision ranking")
                        chosen = actions[ranked[0][0]]
                except Exception as exc:
                    raise RuntimeError(f"seed={seed}, seat={seat}, decision={len(latency)}") from exc
                latency.append((perf_counter() - start) * 1_000)
                moves[seat] = chosen
                kinds[str(chosen.action_type).split(".")[-1]] += 1
            observations = env.step(moves)
    latency.sort()
    return {
        "mode": "encoder_only" if encoder_only else "rank_and_tenpai",
        "first_seed": first_seed,
        "games": games,
        "decisions": len(latency),
        "actions": dict(kinds),
        "latency_ms": {
            f"p{p}": round(latency[ceil(p / 100 * len(latency)) - 1], 3) for p in (50, 95, 99, 100)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument(
        "--encoder-only", action="store_true", help="Stress the encoder under frequent calls"
    )
    args = parser.parse_args()
    if args.games < 1 or args.first_seed < 0 or args.first_seed + args.games > 2**64:
        parser.error("Expected a positive count of unsigned 64-bit seeds")
    print(json.dumps(benchmark(args.first_seed, args.games, encoder_only=args.encoder_only), indent=2))

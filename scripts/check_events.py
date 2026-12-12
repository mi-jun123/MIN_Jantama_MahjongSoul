"""Check seat-visible MJAI hand reconstruction against local RiichiEnv decisions.

This benchmark has no browser or network connection. It reads no external
game data. The engine's own observation is used only as the independent
expected result, never to fill in missed events.
"""

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from time import perf_counter_ns

from riichienv import GameRule, RiichiEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun.game import tile  # noqa: E402
from scripts.bench_model import _stress_choice  # noqa: E402

DECK = Counter(tile(i) for i in range(136))


@dataclass
class VisibleHand:
    seat: int
    hand: list[str] = field(default_factory=list)
    drawn: str | None = None
    ready: bool = False

    def update(self, event: dict):
        kind = event["type"]
        if kind in ("start_game", "end_kyoku", "end_game", "hora", "ryukyoku"):
            self.hand.clear()
            self.drawn = None
            self.ready = False
            return
        if kind == "start_kyoku":
            self.ready = False
            self.drawn = None
            self.hand = list(event["tehais"][self.seat])
            if len(self.hand) != 13 or Counter(self.hand) - DECK:
                raise ValueError("起手信息不完整")
            self.ready = True
            return
        if event.get("actor") != self.seat:
            return
        if not self.ready:
            raise ValueError("需要从本局起手重新同步")
        if kind == "tsumo":
            face = event["pai"]
            if len(self.hand) % 3 != 1 or face not in DECK or self.hand.count(face) >= DECK[face]:
                self.ready = False
                raise ValueError("摸牌重复或无效")
            self.hand.append(face)
            self.drawn = face
        elif kind in ("dahai", "chi", "pon", "daiminkan", "ankan", "kakan"):
            remaining = self.hand.copy()
            consumed = [event["pai"]] if kind in ("dahai", "kakan") else event["consumed"]
            expected = {"chi": 2, "pon": 2, "daiminkan": 3, "ankan": 4}.get(kind, 1)
            before = 1 if kind in ("pon", "chi", "daiminkan") else 2
            self.ready = False
            if len(remaining) % 3 != before or len(consumed) != expected:
                raise ValueError("动作顺序或消耗牌数不一致")
            for face in consumed:
                remaining.remove(face)
            self.hand = remaining
            self.drawn = None
            self.ready = True


def benchmark(first_seed: int, games: int):
    rng = random.Random(104)
    kinds = Counter()
    windows = 0
    timings = []
    for seed in range(first_seed, first_seed + games):
        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_mjsoul(), validate_actions=True)
        players = [VisibleHand(i) for i in range(4)]
        observations = env.reset(seed=seed)
        while not env.done():
            actions = {}
            for seat, obs in sorted(observations.items()):
                state = players[seat]
                for event in obs.events:
                    start = perf_counter_ns()
                    state.update(event)
                    elapsed = perf_counter_ns() - start
                    if event.get("actor") == seat:
                        kinds[event["type"]] += 1
                        if event["type"] == "tsumo":
                            timings.append(elapsed)
                expected = Counter(tile(i) for i in obs.hand)
                drawn = tile(obs.drawn_tile) if obs.drawn_tile is not None else None
                if not state.ready or Counter(state.hand) != expected or state.drawn != drawn:
                    raise RuntimeError(f"事件视角与规则不一致，seed={seed} seat={seat} window={windows}")
                actions[seat] = _stress_choice(obs.legal_actions(), rng)
                windows += 1
            observations = env.step(actions)
    timings.sort()
    return {
        "first_seed": first_seed,
        "hanchan": games,
        "windows_checked": windows,
        "self_events": dict(kinds),
        "self_draw_update_us": {
            f"p{p}": timings[ceil(len(timings) * p / 100) - 1] / 1000 for p in (50, 95)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--games", type=int, default=8)
    args = parser.parse_args()
    if args.games < 1 or args.first_seed < 0 or args.first_seed + args.games > 2**64:
        parser.error("请给出有效种子和正数场次")
    print(json.dumps(benchmark(args.first_seed, args.games), ensure_ascii=False, indent=2))

"""Verify pre-call recommendations against independent local RiichiEnv branches.

Sample pon and singleton discards frequently. The sampling policy never uses
the advice. Verify each proposed chi/pon in a clone with other seats passing,
so even a call preempted in the sample can be checked. This measures legality
and route coverage, not win rate. Steps and seats are zero-based.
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
from quehun.calls import advise_call  # noqa: E402
from quehun.context import TableContext  # noqa: E402
from quehun.game import tile  # noqa: E402

WINDS = "ESWN"
DEFAULT_SEEDS = 25
DEFAULT_STEPS = 145
ROUTES = {
    "自风役牌": "seat_wind",
    "场风役牌": "round_wind",
    "连风牌（自风、场风）": "double_wind",
    "对对和路线": "toitoi",
    "三元役牌": "dragon",
    "断幺路线": "tanyao",
    "染手路线": "flush",
}


def _context(obs, offered: int) -> TableContext:
    seat = obs.player_id
    melds = obs.melds
    # Filter by physical ID before converting to faces. The called discards
    # disappeared from the screen and the current offer is supplied separately.
    removed = {group.called_tile for groups in melds for group in groups if group.opened}
    removed.add(offered)
    seats = [(seat + offset) % 4 for offset in range(4)]
    return TableContext(
        seat_wind=WINDS[(seat - obs.oya) % 4],
        round_wind=WINDS[obs.round_wind],
        indicators=[tile(t) for t in obs.dora_indicators],
        riichi=[obs.riichi_declared[p] for p in seats],
        rivers=[[tile(t) for t in obs.discards[p] if t not in removed] for p in seats],
        melds=[tile(t) for group in melds[seat] for t in group.tiles],
    )


def _route(following, discard: int, table: TableContext, advice: dict) -> str:
    after = list(following.hand)
    after.remove(discard)
    if calculate_shanten(after) != advice["shanten"]:
        raise ValueError("舍牌后向听数不符")
    # Check against the engine's actual groups, independent of the flattened
    # meld reconstruction used by the sidebar. Red fives still share a face.
    groups = [{tile(t)[:2] for t in group.tiles} for group in following.melds[following.player_id]]
    concealed = Counter(tile(t)[:2] for t in after)
    triplets = {t for t, n in concealed.items() if n == 3}
    triplets.update(next(iter(group)) for group in groups if len(group) == 1)
    faces = set(concealed).union(*groups)
    seat, round_ = table.seat_wind, table.round_wind
    conditions = {
        "seat_wind": seat != round_ and seat in triplets,
        "round_wind": seat != round_ and round_ in triplets,
        "double_wind": seat == round_ and seat in triplets,
        "dragon": bool(triplets.intersection("PFC")),
        "flush": len({t[1] for t in faces if len(t) == 2}) == 1,
        "tanyao": all(len(t) == 2 and t[0] not in "19" for t in faces),
        "toitoi": advice["action"] == "pon"
        and advice["shanten"] == 0
        and all(len(group) == 1 for group in groups)
        and sorted(n for n in concealed.values() if n != 3) in ([1], [2, 2]),
    }
    label = advice["reason"].split("，", 1)[0]
    route = ROUTES.get(label)
    if not conditions.get(route):
        raise ValueError(f"未识别或不成立的役种路线 {label}")
    return route


def _check(env, observations, seat, moves, calls, report):
    obs = observations[seat]
    last = obs.events[-1]
    offered, origin = last["pai"], (last["actor"] - seat) % 4
    if any(tile(a.tile) != offered for a in calls):
        raise ValueError("来牌与引擎允许的吃碰不匹配")
    table = _context(obs, calls[0].tile)
    report["windows"] += 1
    report["window_seat_winds"][table.seat_wind] += 1
    report["window_round_winds"][table.round_wind] += 1
    legal = {
        ("chi" if a.action_type == T.CHI else "pon", tuple(sorted(tile(t) for t in a.consume_tiles))): a
        for a in calls
    }
    advice = advise_call(
        [tile(t) for t in obs.hand], offered, origin, table, available={kind for kind, _ in legal}
    )
    if not advice or advice["seat"] != origin or advice["offered"] != offered:
        raise ValueError("建议缺失或来牌信息不符")
    action = advice["action"]
    if action not in report["actions"]:
        raise ValueError(f"动作无效 {action}")
    report["actions"][action] += 1
    if action != "check" and any(a.action_type == T.RON for a in moves):
        raise ValueError("未优先核对和牌")
    if action in ("pass", "check"):
        if action == "pass" and not any(a.action_type == T.PASS for a in moves):
            raise ValueError("引擎不允许过")
        if advice["consumed"] or advice["discard"] is not None:
            raise ValueError("非吃碰建议不应消耗手牌或指定舍牌")
        return

    report["recommendations"] += 1
    choice = legal.get((action, tuple(sorted(advice["consumed"]))))
    if choice is None:
        raise ValueError(f"非法吃碰组合 {action} {advice['consumed']}")
    report["legal_combinations"] += 1
    branch = {
        player: next(a for a in view.legal_actions() if a.action_type == T.PASS)
        for player, view in observations.items()
        if player != seat
    }
    branch[seat] = choice
    following = env.clone().step(branch)[seat]
    discards = {tile(a.tile): a.tile for a in following.legal_actions() if a.action_type == T.DISCARD}
    if advice["discard"] not in discards:
        raise ValueError(f"非法后续舍牌 {advice['discard']}")
    report["legal_discards"] += 1
    route = _route(following, discards[advice["discard"]], table, advice)
    report["routes"][route] += 1


def benchmark(first_seed: int = 0, seeds: int = DEFAULT_SEEDS, steps: int = DEFAULT_STEPS) -> dict:
    if first_seed < 0 or seeds < 1 or first_seed + seeds > 2**64 or steps < 1:
        raise ValueError("请给出有效的 64 位无符号种子范围和正数步数")
    report = {
        "first_seed": first_seed,
        "seeds": seeds,
        "max_steps_per_seed": steps,
        "windows": 0,
        "recommendations": 0,
        "legal_combinations": 0,
        "legal_discards": 0,
        "actions": dict.fromkeys(("chi", "pon", "pass", "check"), 0),
        "routes": dict.fromkeys(ROUTES.values(), 0),
        "window_seat_winds": dict.fromkeys(WINDS, 0),
        "window_round_winds": dict.fromkeys(WINDS, 0),
    }
    for seed in range(first_seed, first_seed + seeds):
        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_mjsoul(), validate_actions=True)
        observations = env.reset(seed=seed)
        rng = Random(seed)
        for step in range(steps):
            if not observations or env.done():
                break
            choices = {}
            for seat, obs in sorted(observations.items()):
                moves = sorted(
                    obs.legal_actions(), key=lambda a: (int(a.action_type), a.tile or 0, a.consume_tiles)
                )
                discards = [a for a in moves if a.action_type == T.DISCARD]
                counts = Counter(t // 4 for t in obs.hand)
                singles = [a for a in discards if counts[a.tile // 4] == 1]
                calls = [a for a in moves if a.action_type in (T.CHI, T.PON)]
                pons = [a for a in calls if a.action_type == T.PON]
                choices[seat] = rng.choice(pons or singles or discards or moves)
                if calls:
                    try:
                        _check(env, observations, seat, moves, calls, report)
                    except Exception as exc:
                        raise RuntimeError(f"seed={seed}, step={step}, seat={seat}: {exc}") from exc
            observations = env.step(choices)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Maximum steps per seed")
    parser.add_argument("--output", type=Path, help="Also save the UTF-8 JSON summary")
    args = parser.parse_args(argv)
    try:
        summary = json.dumps(benchmark(args.first_seed, args.seeds, args.steps), indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(summary + "\n", encoding="utf-8")
        print(summary)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

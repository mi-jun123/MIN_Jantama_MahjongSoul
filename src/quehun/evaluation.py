"""Paired local experiments. The seat controller has the same inputs as the practice user."""

import argparse
import json
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from .coach import Coach
from .game import Game
from .mortal.artifacts import POLICY
from .ranking import GOLD_SOUTH, RankProfile

RESAMPLE_SEED = 17
RESAMPLES = 2000


@dataclass(frozen=True)
class Match:
    seed: int
    seat: int
    engine: str
    points: int
    place: int
    net: int
    decisions: int


def simulate(seed: int, seat: int, player: Coach, rivals: Coach, profile: RankProfile) -> Match:
    # A benchmark cannot silently change engine halfway through.
    for coach in (player, rivals):
        if coach.mode == "auto" and coach.model is None:
            raise RuntimeError("请先通过模型校验。评测不允许自动退回规则策略。")
    game = Game(seed, rivals.choose, human=seat)
    decisions = 0
    for _ in range(4000):
        if game.phase == "game_end":
            break
        if game.phase == "round_end":
            game.next_round()
        else:
            game.play(player.choose(game.obs))
            decisions += 1
    else:
        raise RuntimeError(f"对局没有结束，seed={seed} seat={seat}")
    if player.fallbacks or rivals.fallbacks:
        raise RuntimeError(f"检测到模型降级，取消比较，seed={seed} seat={seat}")
    totals = [p["score"] for p in game.view()["players"]]
    if sum(totals) != 100_000:
        raise RuntimeError(f"终局总点数有误，seed={seed} seat={seat}")
    place = sorted(range(4), key=lambda s: (-totals[s], s)).index(seat) + 1
    return Match(
        seed, seat, player.name, profile.points(totals, seat), place, totals[seat] - 25000, decisions
    )


def summary(rows: list[Match]):
    return {
        "engine": rows[0].engine,
        "matches": len(rows),
        "avg_pt": mean(r.points for r in rows),
        "avg_place": mean(r.place for r in rows),
        "avg_net": mean(r.net for r in rows),
        "first_rate": mean(r.place == 1 for r in rows),
        "fourth_rate": mean(r.place == 4 for r in rows),
    }


def paired_summary(reference: list[Match], candidate: list[Match]):
    if not reference or len(reference) % 4:
        raise ValueError("每个种子必须各有四个起始座位")
    blocks = {}
    for a, b in zip(reference, candidate, strict=True):
        if a.engine != reference[0].engine or b.engine != candidate[0].engine:
            raise ValueError("同一组不能混合不同策略")
        if (a.seed, a.seat) != (b.seed, b.seat):
            raise ValueError("实验的种子与起始座位不配对")
        blocks.setdefault(a.seed, {})[a.seat] = (
            b.points - a.points,
            int(b.place == 4) - int(a.place == 4),
        )
    if any(set(seats) != set(range(4)) for seats in blocks.values()) or len(blocks) * 4 != len(
        reference
    ):
        raise ValueError("座位重复或缺失")
    # A seed, including its four rotations, is the unit of resampling.
    delta = [
        (mean(d[0] for d in seats.values()), mean(d[1] for d in seats.values()))
        for seats in blocks.values()
    ]
    report = {
        "baseline": summary(reference),
        "candidate": summary(candidate),
        "independent_seeds": len(delta),
        "pt_diff": mean(x for x, _ in delta),
        "fourth_rate_diff": mean(y for _, y in delta),
        "paired_bootstrap_95": None,
    }
    # Do not report misleadingly precise intervals on a tiny smoke-test sample.
    if len(delta) >= 30:
        rng = random.Random(RESAMPLE_SEED)
        samples = []
        for _ in range(RESAMPLES):
            batch = rng.choices(delta, k=len(delta))
            samples.append((mean(x for x, _ in batch), mean(y for _, y in batch)))
        report["paired_bootstrap_95"] = {
            name: [values[RESAMPLES // 40 - 1], values[RESAMPLES * 39 // 40 - 1]]
            for name, values in (
                ("pt_diff", sorted(x for x, _ in samples)),
                ("fourth_rate_diff", sorted(y for _, y in samples)),
            )
        }
    return report


def rotation(seed: int, *, profile: RankProfile, opponents: str) -> tuple[list[Match], list[Match]]:
    """Run a complete paired block. Each process caches only its ONNX sessions."""
    if opponents not in ("rules", "mortal"):
        raise ValueError("未知的对手配置")
    rules, model = Coach("rules"), Coach("auto")
    rivals = rules if opponents == "rules" else model
    if model.model is None:
        raise RuntimeError("请先通过模型校验。评测不允许自动退回规则策略。")
    reference, candidate = [], []
    for seat in range(4):
        reference.append(simulate(seed, seat, rules, rivals, profile))
        candidate.append(simulate(seed, seat, model, rivals, profile))
    return reference, candidate


def main():
    parser = argparse.ArgumentParser(description="规则策略和 Mortal 对阵相同三家对手，轮换四个座位")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--opponents", choices=["rules", "mortal"], default="rules")
    parser.add_argument("--workers", type=int, default=1, help="按种子分配的本地进程数，默认串行")
    parser.add_argument("--rank", choices=["雀杰", "雀豪"], default="雀杰")
    parser.add_argument("--stars", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--output", type=Path, default=Path("reports/paired.json"))
    args = parser.parse_args()
    if args.seeds < 1 or args.first_seed < 0 or args.first_seed + args.seeds > 2**64:
        parser.error("需要至少一个有效的 64 位无符号种子")
    if args.workers < 1:
        parser.error("进程数必须为正数")
    profile = GOLD_SOUTH[args.rank, args.stars]
    reference, candidate = [], []
    run = partial(rotation, profile=profile, opponents=args.opponents)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    workers = min(args.seeds, args.workers)
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        results = pool.map(run, seeds) if pool else map(run, seeds)
        for seed, (base, trial) in zip(seeds, results, strict=True):
            reference.extend(base)
            candidate.extend(trial)
            print(f"完成种子 {seed}，每组已打 {len(candidate)} 个半庄", flush=True)
    report = paired_summary(reference, candidate)
    report.update(
        {
            "profile": profile.name,
            "game_mode": "4p-red-half",
            "rules": "GameRule.default_mjsoul",
            "opponents": args.opponents,
            "first_seed": args.first_seed,
            "bootstrap": {"unit": "seed", "seed": RESAMPLE_SEED, "draws": RESAMPLES},
            "model_sha256": POLICY.sha256,
            "versions": {
                "python": platform.python_version(),
                **{name: version(name) for name in ["riichienv", "onnxruntime", "mjai", "numpy"]},
            },
        }
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    report["matches"] = [asdict(row) for row in reference + candidate]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

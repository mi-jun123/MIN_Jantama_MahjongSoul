"""Offline mechanism demo using only the first eligible decision per training game.

The same seed and recorded prefix reproduce the decision point. Later draws,
calls, round counts and consumption of randomness may diverge. These realized
outcomes are neither action values nor a comparison of policy strength.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..coach import Coach
from ..game import Game, SeatObservation
from . import audit, dataset
from .pace import LowImpact
from .parallel import LocalPool, ordered


def _alternative(state: dict, recorded: int) -> int | None:
    """Only this seat's visible information and its actual move enter selection."""
    actions = state["actions"]
    actual = actions[recorded]
    if (
        state["round_wind"] not in ("S", "W")
        or state["declaring"]
        or not any(state["riichi_accepted"][1:])
        or actual["type"] != "dahai"
    ):
        return None
    different = [
        i for i, a in enumerate(actions) if a["type"] == "dahai" and a["tile"] != actual["tile"]
    ]
    return min(different, key=lambda i: not actions[i]["tsumogiri"], default=None)


def _finish(
    seed: int, prefix: list[tuple[dict, int]], pace: LowImpact | None, *, recorded: int
) -> tuple[tuple[int, int], ...]:
    """Check the teacher at the pivot and play on without any later records."""
    cursor = 0
    coach = Coach("auto")
    if coach.model is None:
        raise RuntimeError("分支需要本地 Mortal，禁止降级")

    def teacher(obs: SeatObservation) -> int:
        index = coach.choose(obs)
        if coach.fallbacks or coach.model is None:
            raise RuntimeError("分支中 Mortal 发生降级，结果作废")
        return index

    def choose(obs: SeatObservation) -> int:
        nonlocal cursor
        if pace:
            pace.checkpoint()
        if cursor < len(prefix):
            state, action = prefix[cursor]
            if dataset.visible_input(obs) != state:
                raise ValueError(f"分支前缀第 {cursor + 1} 步的可见局面或合法动作不符")
            cursor += 1
            if cursor == len(prefix) and teacher(obs) != recorded:
                raise ValueError("决策点的 Mortal 教师动作与原始记录不符")
            return action
        return teacher(obs)

    table = Game(seed, choose, human=0)
    for _ in range(4000):
        if table.phase == "game_end":
            break
        if table.phase == "round_end":
            table.next_round()
        else:
            table.play(choose(table.obs))
    else:
        raise RuntimeError("分支未在上限内结束")
    if cursor != len(prefix):
        raise ValueError("分支未到达指定决策")
    scores = [p["score"] for p in table.view()["players"]]
    if len(scores) != 4 or sum(scores) != 100000:
        raise ValueError("分支终局点数不守恒")
    return tuple(zip(scores, dataset._ranks(scores), strict=True))


def _outcome(action: dict, score: int, rank: int) -> dict:
    return {"action": action["tile"], "tsumogiri": action["tsumogiri"], "score": score, "rank": rank}


def _inspect(task: tuple[Path, dict], pace: LowImpact | None) -> tuple[bytes, bytes, dict | None]:
    """Return only small digests and a single focal seat's paired result."""
    path, source = task
    if path.resolve() != path or not path.is_file():
        raise ValueError("训练场次必须是独立的本地文件")
    game = dataset.load_game(path)
    meta = game["meta"]
    seed = meta["seed"]
    if meta["split"] != "train" or any(meta[k] != v for k, v in source.items()):
        raise ValueError("训练场次与当前四家 Mortal 生成环境不一致")
    audit._replay(game, pace)
    checksum = bytes.fromhex(game["sha256"])
    prefix = []
    for row in game["samples"]:
        state = row["input"]
        recorded = row["label"]["action"]
        prefix.append((state, recorded))
        alternative = _alternative(state, recorded)
        if alternative is None:
            continue
        control = _finish(seed, prefix, pace, recorded=recorded)
        for sample in game["samples"]:
            label = sample["label"]
            if control[sample["input"]["seat"]] != (label["score"], label["rank"]):
                raise ValueError("原动作对照续跑的终局分数或顺位与存档不符")
        prefix[-1] = (state, alternative)
        raw = json.dumps([seed, prefix], sort_keys=True, separators=(",", ":")).encode()
        signature = hashlib.sha256(raw).digest()
        score, rank = _finish(seed, prefix, pace, recorded=recorded)[state["seat"]]
        old, actions = row["label"], state["actions"]
        return (
            checksum,
            signature,
            {
                "seed": seed,
                **{k: state[k] for k in ("round_wind", "kyoku", "honba", "seat")},
                "recorded": _outcome(actions[recorded], old["score"], old["rank"]),
                "alternative": _outcome(actions[alternative], score, rank),
            },
        )
    return checksum, b"", None


def inspect_branches(
    root: Path | str,
    *,
    limit: int = 32,
    pace: LowImpact | None = None,
    pool: LocalPool | None = None,
    preview: int = 0,
) -> dict:
    """Inspect Mortal train in seed order. Hash the 32-byte digests of eligible prefixes.

    A nonzero preview adds a snapshot of the first N games from the same run.
    Serial and parallel modes call the same worker and reduce in submission order.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("场次上限须为正整数")
    if type(preview) is not int or not 0 <= preview <= limit:
        raise ValueError("预览场数必须在零与场次上限之间")
    if pace is not None and pool is not None:
        raise ValueError("不能同时使用单进程限速与并行模式")
    controller = pool or pace
    train = Path(root).resolve() / "train"
    if train.resolve() != train:
        raise ValueError("训练分区不能通过链接读取")
    paths = sorted(train.glob("mortal-*.json.gz"))[:limit]
    if not paths:
        raise ValueError("没有可检查的四家 Mortal 训练场次")
    if preview > len(paths):
        raise ValueError("可用训练场次不足以生成预览")
    source = dataset._provenance("mortal")
    fingerprint = hashlib.sha256()
    selected = hashlib.sha256()
    report = {
        "games": 0,
        "eligible_games": 0,
        "controls_matched": 0,
        "score_changed": 0,
        "rank_changed": 0,
        "entered_fourth": 0,
        "left_fourth": 0,
        "first_fourth_change": None,
    }
    tasks = ((path, source) for path in paths)
    for checksum, signature, event in ordered(_inspect, tasks, pace=pace, pool=pool):
        fingerprint.update(checksum)
        selected.update(signature)
        report["games"] += 1
        if event is not None:
            old, changed = event["recorded"], event["alternative"]
            rank = changed["rank"]
            report["controls_matched"] += 1
            report["eligible_games"] += 1
            report["score_changed"] += changed["score"] != old["score"]
            report["rank_changed"] += rank != old["rank"]
            report["entered_fourth"] += rank == 4 and old["rank"] != 4
            report["left_fourth"] += rank != 4 and old["rank"] == 4
            if (rank == 4) != (old["rank"] == 4) and report["first_fourth_change"] is None:
                report["first_fourth_change"] = event
        if report["games"] == preview:
            report["preview"] = {
                **report,
                "source_sha256": fingerprint.hexdigest(),
                "prefix_sha256": selected.hexdigest(),
            }
        if controller:
            controller.checkpoint()
            controller.progress(report["games"], len(paths))
    return {**report, "source_sha256": fingerprint.hexdigest(), "prefix_sha256": selected.hexdigest()}

"""Offline four-seat rotations. Strategies receive only their own SeatObservation."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from typing import Protocol

from riichienv import ActionType as A
from riichienv import calculate_shanten

from ..coach import Coach
from ..game import Game, SeatObservation
from ..mortal import MortalPolicy
from ..mortal.artifacts import POLICY

_RESAMPLES = 2000
_BOOTSTRAP_SEED = 17
_MIN_SEEDS = 30


class Player(Protocol):
    def choose(self, obs: SeatObservation) -> int: ...


@dataclass(frozen=True)
class Policy:
    """A reproducibly named factory. Every call must return a fresh seat controller."""

    name: str
    factory: Callable[[], Player]
    version: str
    pool: str = "train"

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.name, self.version)) or not callable(
            self.factory
        ):
            raise ValueError("策略需要名称、版本和工厂函数")
        if self.pool not in ("train", "holdout"):
            raise ValueError("对手池名称无效")

    def info(self):
        return {"name": self.name, "version": self.version, "pool": self.pool}


class _Mortal:
    def __init__(self):
        # Do not use Coach('auto'), which intentionally recovers from a missing model.
        self.model = MortalPolicy()

    def choose(self, obs):
        ranked = self.model.rank(obs)
        if sorted(i for i, _ in ranked) != list(range(len(obs.legal_actions()))) or not all(
            type(i) is int and isfinite(q) for i, q in ranked
        ):
            raise RuntimeError("模型未给出完整的合法排序")
        return ranked[0][0]


class _Safe:
    """Independent closed-hand opponent. Fold against riichi before optimizing shape."""

    def choose(self, obs):
        actions = obs.legal_actions()
        threats = [
            {t // 4 for t in obs.discards[s]}
            for s in range(4)
            if s != obs.player_id and obs.riichi_declared[s]
        ]
        for i, action in enumerate(actions):
            if action.action_type in (A.TSUMO, A.RON):
                return i
        for i, action in enumerate(actions):
            if action.action_type == A.PASS or (action.action_type == A.RIICHI and not threats):
                return i
        options = []
        for i, action in enumerate(actions):
            if action.action_type != A.DISCARD:
                continue
            rest = list(obs.hand)
            rest.remove(action.tile)
            safe = sum(action.tile // 4 in river for river in threats)
            options.append(
                (-safe, calculate_shanten(rest), action.tile != obs.drawn_tile, action.tile, i)
            )
        if not options:
            raise RuntimeError("保守基线没有可执行的动作")
        return min(options)[-1]


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_candidate(path: Path, digest: str):
    if _sha(path) != digest:
        raise RuntimeError("候选权重已改变，取消本次比较")
    from .contender import load_contender

    player = load_contender(path)
    if _sha(path) != digest:
        raise RuntimeError("候选权重在加载时改变，取消本次比较")
    return player


def policy(name: str, *, model_path: Path | None = None) -> Policy:
    """Select a built-in controller or an explicitly supplied offline candidate."""
    if model_path is not None:
        if name != "candidate":
            raise ValueError("仅 candidate 可以指定候选权重")
        path = Path(model_path).resolve(strict=True)
        digest = _sha(path)
        return Policy(name, partial(_load_candidate, path, digest), digest)
    if name == "rules":
        return Policy(name, partial(Coach, "rules"), "rules-v1")
    if name == "mortal":
        return Policy(name, _Mortal, POLICY.sha256)
    if name == "safe":
        return Policy(name, _Safe, "closed-defense-v1", "holdout")
    raise ValueError("找不到指定策略或缺少候选文件")


@dataclass(frozen=True)
class Match:
    seed: int
    seat: int
    player: str
    opponent: str
    place: int
    net_points: int
    hands: int
    deal_ins: int
    deal_in_loss: int


def play_match(seed: int, seat: int, player: Policy, opponent: Policy) -> Match:
    """Play one complete hanchan. Never pass a game or another seat to a player."""
    if type(seat) is not int or seat not in range(4) or type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("种子或座位无效")
    controllers = [(player if s == seat else opponent).factory() for s in range(4)]
    if len({id(c) for c in controllers}) != 4:
        raise ValueError("每个座位必须有独立的策略实例")
    if any(isinstance(c, Coach) and c.mode == "auto" and c.model is None for c in controllers):
        raise RuntimeError("评测不允许缺少模型时自动降级")

    def choose(obs: SeatObservation) -> int:
        controller = controllers[obs.player_id]
        n = len(obs.legal_actions())
        index = controller.choose(obs)
        if type(index) is not int or not 0 <= index < n:
            raise ValueError(f"非法动作，座位 {obs.player_id} 有 {n} 个选择")
        if getattr(controller, "fallbacks", 0):
            raise RuntimeError("评测不允许策略降级")
        return index

    game = Game(seed, choose, human=seat)
    hands = deal_ins = loss = 0
    for _ in range(4000):
        if game.phase == "playing":
            game.play(choose(game.obs))
            continue
        view = game.view()
        hands += 1
        # The public settlement includes any riichi deposit paid in this hand.
        # A multiple ron counts as one deal-in with the combined net loss.
        if view["result"]["title"].endswith("自家放铳"):
            if view["result"]["deltas"][seat] >= 0:
                raise RuntimeError("放铳局结算未扣点")
            deal_ins += 1
            loss -= view["result"]["deltas"][seat]
        if game.phase == "game_end":
            totals = [p["score"] for p in view["players"]]
            if sum(totals) != 100_000:
                raise RuntimeError("半庄结算不一致")
            place = sorted(range(4), key=lambda s: (-totals[s], s)).index(seat) + 1
            return Match(
                seed,
                seat,
                player.name,
                opponent.name,
                place,
                totals[seat] - 25_000,
                hands,
                deal_ins,
                loss,
            )
        game.next_round()
    raise RuntimeError("半庄未能在决策上限内结束")


def _metrics(rows: Sequence[Match]) -> dict[str, float]:
    return {
        "mean_place": fmean(r.place for r in rows),
        "fourth_rate": fmean(r.place == 4 for r in rows),
        "first_rate": fmean(r.place == 1 for r in rows),
        "mean_net_points": fmean(r.net_points for r in rows),
        "mean_deal_ins": fmean(r.deal_ins for r in rows),
        "mean_deal_in_loss": fmean(r.deal_in_loss for r in rows),
    }


def _blocks(rows: Sequence[Match]) -> dict[int, list[Match]]:
    if not rows or len({(r.player, r.opponent) for r in rows}) != 1:
        raise ValueError("每组必须且只能包含一对固定策略")
    blocks = {}
    for row in rows:
        blocks.setdefault(row.seed, []).append(row)
    if any(sorted(r.seat for r in block) != [0, 1, 2, 3] for block in blocks.values()):
        raise ValueError("同一种子需要四个不重复的座位")
    return blocks


def _difference(a, b):
    return {key: b[key] - value for key, value in a.items()}


def _intervals(blocks):
    # Resample paired four-seat seed differences jointly across all metrics.
    if len(blocks) < _MIN_SEEDS:
        return None
    rng = random.Random(_BOOTSTRAP_SEED)
    draws = {key: [] for key in blocks[0]}
    for _ in range(_RESAMPLES):
        batch = rng.choices(blocks, k=len(blocks))
        for key, values in draws.items():
            values.append(fmean(item[key] for item in batch))
    lo = _RESAMPLES // 40
    result = {}
    for key, values in draws.items():
        values.sort()
        result[key] = [values[lo - 1], values[-lo - 1]]
    return result


def paired_summary(baseline: Sequence[Match], candidate: Sequence[Match]) -> dict:
    a, b = _blocks(baseline), _blocks(candidate)
    if a.keys() != b.keys() or baseline[0].opponent != candidate[0].opponent:
        raise ValueError("配对的种子或对手不一致")
    changes = [_difference(_metrics(a[seed]), _metrics(b[seed])) for seed in sorted(a)]
    reference, trial = _metrics(baseline), _metrics(candidate)
    return {
        "seeds": len(a),
        "matches_per_policy": len(baseline),
        "baseline": reference,
        "candidate": trial,
        "candidate_minus_baseline": _difference(reference, trial),
        "paired_bootstrap_95": _intervals(changes),
        "note": "种子不足 30，结果仅用于流程核验。"
        if len(a) < _MIN_SEEDS
        else "区间按配对种子整组重采样。",
    }


@dataclass(frozen=True)
class _Job:
    seed: int
    seat: int
    arm: str
    player: Policy
    opponent: Policy


def _play(job: _Job) -> Match:
    try:
        return play_match(job.seed, job.seat, job.player, job.opponent)
    except Exception as exc:
        raise RuntimeError(
            f"对弈失败，种子 {job.seed}，座位 {job.seat}，{job.player.name} 对 {job.opponent.name}"
        ) from exc


def _execute(todo, workers):
    if workers == 1:
        for index, job in todo:
            yield index, _play(job)
    elif todo:
        # Spawn avoids inheriting the coordinator's SQLite connection and
        # any native inference sessions on platforms that default to fork.
        pool = ProcessPoolExecutor(max_workers=min(workers, len(todo)), mp_context=get_context("spawn"))
        try:
            futures = {pool.submit(_play, job): index for index, job in todo}
            for future in as_completed(futures):
                yield futures[future], future.result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def _checkpoint(path, manifest, jobs, workers):
    """A single coordinator commits one numeric result per completed game."""
    journal = path.with_suffix(".sqlite3")
    resume = journal.is_file()
    if path.exists() and not resume:
        raise FileExistsError("已有报告缺少对应的断点库，请换用新的输出文件")
    with closing(sqlite3.connect(journal)) as db:
        if not resume:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE arena (id INTEGER PRIMARY KEY, data TEXT NOT NULL)")
                db.execute("INSERT INTO arena VALUES (-1,?)", (manifest,))
        if db.execute("SELECT data FROM arena WHERE id=-1").fetchone() != (manifest,):
            raise ValueError("实验配置、代码、种子或权重改变，不能复用原断点")
        records = {}
        for index, data in db.execute("SELECT id,data FROM arena WHERE id>=0"):
            if index >= len(jobs):
                raise ValueError("断点库含有未计划的对局")
            job = jobs[index]
            row = Match(**json.loads(data))
            if (row.seed, row.seat, row.player, row.opponent) != (
                job.seed,
                job.seat,
                job.player.name,
                job.opponent.name,
            ) or not (
                row.place in range(1, 5)
                and row.hands > 0
                and 0 <= row.deal_ins <= row.hands
                and row.deal_in_loss >= 0
                and bool(row.deal_in_loss) == bool(row.deal_ins)
            ):
                raise ValueError("已保存的对局与实验计划不匹配")
            records[index] = row
        todo = [(i, job) for i, job in enumerate(jobs) if i not in records]
        for index, row in _execute(todo, workers):
            with db:
                db.execute("INSERT INTO arena VALUES (?,?)", (index, json.dumps(asdict(row))))
            records[index] = row
    return [records[i] for i in range(len(jobs))]


def _versions(policies):
    root = Path(__file__).resolve().parents[1]
    files = ["research/arena.py", "game/__init__.py", "game/view.py"]
    versions = {"python": platform.python_version(), "riichienv": version("riichienv")}
    factories = [p.factory.func if isinstance(p.factory, partial) else p.factory for p in policies]
    if Coach in factories or _load_candidate in factories:
        files += ["analysis.py", "coach.py"]
    if _Mortal in factories:
        files += ["mortal/artifacts.py", "mortal/policy.py"]
        versions.update({name: version(name) for name in ("numpy", "mjai", "onnxruntime")})
    if _load_candidate in factories:
        files += ["research/contender.py", "research/dataset.py", "research/features.py"]
        versions["numpy"] = version("numpy")
    return {"versions": versions, "code_sha256": {f: _sha(root / f) for f in files}}


def _run(seeds, arms, opponents, pool, output, workers):
    seeds = list(seeds)
    if (
        not seeds
        or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("种子必须为不重复的 64 位无符号整数")
    if type(workers) is not int or workers < 1:
        raise ValueError("进程数必须是正整数")
    if not opponents or len({o.name for o in opponents}) != len(opponents):
        raise ValueError("需要名称不重复的固定对手组")
    if pool != "self" and any(o.pool != pool for o in opponents):
        raise ValueError("训练对手和留出对手必须分开运行")
    config = {
        "format": 1,
        "mode": "self_play" if pool == "self" else "paired",
        "game": "4p-red-half",
        "rules": "GameRule.default_mjsoul",
        "pool": pool,
        "seeds": seeds,
        "players": {key: p.info() for key, p in arms.items()},
        "opponents": [o.info() for o in opponents],
        "bootstrap": {
            "unit": "seed",
            "seed": _BOOTSTRAP_SEED,
            "draws": _RESAMPLES,
            "minimum": _MIN_SEEDS,
        },
        **_versions([*arms.values(), *opponents]),
    }
    manifest = json.dumps(config, sort_keys=True)
    fingerprint = hashlib.sha256(manifest.encode()).hexdigest()
    path = (
        Path(output) if output is not None else Path("reports") / f"arena-{pool}-{fingerprint[:12]}.json"
    )
    if path.suffix.lower() != ".json":
        raise ValueError("报告文件需要 .json 后缀")
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [
        _Job(seed, seat, key, player, rival)
        for rival in opponents
        for seed in seeds
        for seat in range(4)
        for key, player in arms.items()
    ]
    results = _checkpoint(path, manifest, jobs, workers)
    groups = {}
    for rival in opponents:
        rows = {key: [] for key in arms}
        for job, row in zip(jobs, results, strict=True):
            if job.opponent.name == rival.name:
                rows[job.arm].append(row)
        if pool == "self":
            matches = rows["self"]
            groups[rival.name] = {
                "seeds": len(_blocks(matches)),
                "matches": len(matches),
                "summary": _metrics(matches),
                "by_seat": [_metrics([r for r in matches if r.seat == s]) for s in range(4)],
                "note": "相同策略轮换四座用于检查复现和座位差异，不能说明策略强弱。",
            }
        else:
            groups[rival.name] = paired_summary(rows["baseline"], rows["candidate"])
    report = {"experiment": config, "run_id": fingerprint, "groups": groups, "matches": len(results)}
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    Path(stream.name).replace(path)
    return report


def run_arena(
    seeds: Iterable[int],
    *,
    candidate: Policy,
    baseline: Policy,
    opponents: Sequence[Policy],
    pool: str = "train",
    output: Path | None = None,
    workers: int = 1,
) -> dict:
    """Compare the same seed/seat pairs separately for each fixed opponent group."""
    if pool not in ("train", "holdout"):
        raise ValueError("请指定 train 或 holdout 对手池")
    return _run(seeds, {"baseline": baseline, "candidate": candidate}, opponents, pool, output, workers)


def run_selfplay(
    seeds: Iterable[int], *, player: Policy, output: Path | None = None, workers: int = 1
) -> dict:
    """Four fresh copies of one strategy at every table, with all four rotations."""
    return _run(seeds, {"self": player}, [player], "self", output, workers)

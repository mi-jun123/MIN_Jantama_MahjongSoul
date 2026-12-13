"""Read-only integrity checks for M5 self-play files, aggregated in canonical order."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

from ..game import Game, SeatObservation
from . import dataset
from .pace import LowImpact
from .parallel import LocalPool, ordered


def _inventory(root: Path, pace: LowImpact | LocalPool | None) -> dict[Path, tuple]:
    """Do not silently skip a misplaced, unfinished or replaced game."""
    files = {}
    for folder in root.iterdir():
        if folder.name not in dataset.SPLITS or not folder.is_dir() or folder.resolve() != folder:
            raise ValueError("数据根目录中有未知分区、链接或散落文件")
        for path in folder.iterdir():
            if pace:
                pace.checkpoint()
            if not path.name.endswith(".json.gz") or not path.is_file() or path.resolve() != path:
                raise ValueError(f"{folder.name} 分区有异常文件或链接，请确认采样已经结束")
            stat = path.stat()
            files[path] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if not files:
        raise ValueError("未发现可审计的完整场次")
    return files


def _replay(
    game: dict,
    pace: LowImpact | None,
    *,
    observer: Callable[[SeatObservation, dict, int], None] | None = None,
) -> None:
    """Check the recorded trajectory. No policy or hidden wall is needed as input."""
    rows = game["samples"]
    cursor = 0

    def choose(obs: SeatObservation) -> int:
        nonlocal cursor
        if pace:
            pace.checkpoint()
        if cursor == len(rows):
            raise ValueError("重放尚未结束，决策记录已用尽")
        row = rows[cursor]
        current = dataset.visible_input(obs)
        if row["input"] != current:
            raise ValueError(f"第 {cursor + 1} 个决策与重放的可见局面或合法动作不一致")
        if observer is not None:
            observer(obs, current, row["label"]["action"])
        cursor += 1
        return row["label"]["action"]

    # Keep seat zero as the interactive seat, just as in dataset._simulate.
    table = Game(game["meta"]["seed"], choose, human=0)
    for _ in range(4000):
        if table.phase == "game_end":
            break
        if table.phase == "round_end":
            table.next_round()
        else:
            table.play(choose(table.obs))
    else:
        raise ValueError("重放未在上限内结束")
    if cursor != len(rows):
        raise ValueError("重放已结束，仍有多余决策")
    scores = [p["score"] for p in table.view()["players"]]
    order = sorted(range(4), key=lambda seat: (-scores[seat], seat))
    for row in rows:
        seat = row["input"]["seat"]
        label = row["label"]
        if (label["score"], label["rank"]) != (scores[seat], order.index(seat) + 1):
            raise ValueError("终局点数或顺位与重放不符")


class _Summary:
    """Only counts of observable decision windows can flow into a report."""

    def __init__(self):
        self.games = 0
        self.seeds = set()
        self.seats = [0] * 4
        self.windows = Counter()
        self.digest = hashlib.sha256()

    def add(self, meta: dict, windows: Counter, checksum: str):
        self.games += 1
        self.seeds.add(meta["seed"])
        for i, count in enumerate(meta["decisions"]):
            self.seats[i] += count
        self.windows.update(windows)
        self.digest.update(bytes.fromhex(checksum))

    def counts(self) -> dict:
        return {"games": self.games, "samples": sum(self.seats)}

    def report(self) -> dict:
        return {
            **self.counts(),
            "unique_seeds": len(self.seeds),
            "decisions_by_seat": self.seats,
            "windows": dict(sorted(self.windows.items())),
            "sha256": self.digest.hexdigest(),
        }


def _window(state: dict) -> str:
    if state["declaring"]:
        return "declaration_discard"
    if state["drawn"] is not None:
        return "draw"
    if any(action["type"] == "none" for action in state["actions"]):
        return "response"
    return "after_call"


class _TrainCoverage:
    """Count decisions with a choice, never which action the player took."""

    def __init__(self):
        self.decisions = Counter()
        self.games = Counter()
        self.discard_options = [0, 0, 0, 0]

    def add(self, inputs: list[dict]) -> None:
        offered = set()
        for state in inputs:
            actions = state["actions"]
            kinds = {a["type"] for a in actions}
            self.decisions.update(kinds)
            offered.update(kinds)
            # Duplicate physical copies do not make a threat response more diverse.
            discards = {a["tile"] for a in actions if a["type"] == "dahai"}
            if len(discards) >= 2:
                self.discard_options[sum(state["riichi"][1:])] += 1
        self.games.update(offered)

    def merge(self, other: _TrainCoverage) -> None:
        self.decisions.update(other.decisions)
        self.games.update(other.games)
        for i, count in enumerate(other.discard_options):
            self.discard_options[i] += count

    def report(self) -> dict:
        return {
            "decisions_by_offer": dict(sorted(self.decisions.items())),
            "games_by_offer": dict(sorted(self.games.items())),
            "discard_choices_by_riichi_opponents": self.discard_options,
        }


class _Verified(NamedTuple):
    """Only metadata, counts and digests cross the process boundary."""

    meta: dict
    windows: Counter
    checksum: str
    fingerprint: bytes
    coverage: _TrainCoverage | None


def _inspect(task: tuple[int, Path, bool], pace: LowImpact | None) -> _Verified:
    number, path, replay = task
    if pace:
        pace.checkpoint()
    try:
        game = dataset.load_game(path)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError(f"第 {number} 场未通过文件、分区或样本校验") from exc
    if replay:
        try:
            _replay(game, pace)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"第 {number} 场重放失败，{exc}") from exc

    # Fingerprint the observable sequence separately from metadata and labels.
    inputs = [row["input"] for row in game["samples"]]
    data = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("ascii")
    coverage = None
    if game["meta"]["split"] == "train":
        coverage = _TrainCoverage()
        coverage.add(inputs)
    result = _Verified(
        game["meta"],
        Counter(map(_window, inputs)),
        game["sha256"],
        hashlib.sha256(data).digest(),
        coverage,
    )
    if pace:
        pace.checkpoint()
    return result


def _check_runs(
    expected: Sequence[dict], sources: dict, policies: dict[str, _Summary], pairs: dict
) -> None:
    """Bind a directory to the original, complete build summaries for every policy."""
    seen = set()
    for build in expected:
        if type(build) is not dict or build.get("policy") not in dataset.POLICIES:
            raise ValueError("无效的采样摘要，找不到对应策略")
        policy = build["policy"]
        if policy in seen or policy not in sources:
            raise ValueError(f"{policy} 采样摘要重复或缺少对应场次")
        seen.add(policy)
        group = policies[policy]
        first = min(group.seeds)
        if max(group.seeds) != first + group.games - 1:
            raise ValueError(f"{policy} 采样种子范围不连续")
        if type(build.get("created")) is not int or not 0 <= build["created"] <= group.games:
            raise ValueError(f"{policy} 采样摘要的新增场数无效")
        actual = {
            **sources[policy],
            "first_seed": first,
            **group.counts(),
            "created": build["created"],
            "reused": group.games - build["created"],
            "splits": {split: pairs[split, policy].counts() for split in dataset.SPLITS},
            "sha256": group.digest.hexdigest(),
        }
        # Compare JSON, not Python's equality between True, 1 and 1.0.
        if json.dumps(actual, sort_keys=True) != json.dumps(build, sort_keys=True):
            raise ValueError(f"{policy} 场次、分区、版本或内容与完整采样摘要不符")
    if seen != set(sources):
        raise ValueError("采样摘要未覆盖数据目录中的全部策略")


def audit_dataset(
    root: str | Path = dataset.DEFAULT_ROOT,
    *,
    replay: bool = False,
    pace: LowImpact | None = None,
    pool: LocalPool | None = None,
    expected_runs: Sequence[dict] | None = None,
) -> dict:
    """Verify a stationary dataset without disclosing labels, moves or individual seeds."""
    if pace is not None and pool is not None:
        raise ValueError("审计不能同时指定单进程限速和进程池")
    controller = pool or pace
    root = Path(root).resolve(strict=True)
    files = _inventory(root, controller)
    all_games = _Summary()
    groups = {split: _Summary() for split in dataset.SPLITS}
    policies = {policy: _Summary() for policy in dataset.POLICIES}
    coverage = {policy: _TrainCoverage() for policy in policies}
    pairs = {(split, policy): _Summary() for split in groups for policy in policies}
    engine = None
    sources = {}
    trajectories = {}
    paths = sorted(files, key=lambda p: p.name)
    tasks = ((i, path, replay) for i, path in enumerate(paths, 1))
    results = ordered(_inspect, tasks, pace=pace, pool=pool)
    for number, result in enumerate(results, 1):
        meta = result.meta
        policy, split, seed = meta["policy"], meta["split"], meta["seed"]
        versions = meta["versions"]
        common = (versions["python"], versions["riichienv"])
        if engine is not None and engine != common:
            raise ValueError("不同场次混用了 Python 或对局引擎版本")
        engine = common
        source = {k: v for k, v in meta.items() if k not in {"seed", "split", "decisions"}}
        if sources.setdefault(policy, source) != source:
            raise ValueError(f"{policy} 混用了不同生成版本")
        if seed in policies[policy].seeds or dataset.split_for_seed(seed) != split:
            raise ValueError("策略和种子重复，或同一种子跨越分区")

        if trajectories.setdefault(result.fingerprint, seed) != seed:
            raise ValueError("不同种子出现完全重复的整场可见局面")
        if result.coverage is not None:
            coverage[policy].merge(result.coverage)
        for group in (all_games, groups[split], policies[policy], pairs[split, policy]):
            group.add(meta, result.windows, result.checksum)
        if controller:
            controller.checkpoint()
            controller.progress(number, len(files))
    if expected_runs is not None:
        _check_runs(expected_runs, sources, policies, pairs)
    if files != _inventory(root, controller):
        raise ValueError("审计期间数据集发生变化，请待采样结束后重新审计")
    # Preserve the original v1 JSON when no mixed lineups were collected.
    reported = [p for p in policies if p not in dataset.MIXED or policies[p].games]
    return {
        "audit_version": 1,
        "replay": replay,
        "matched_runs": expected_runs is not None,
        "sources": sources,
        "training_coverage": {policy: coverage[policy].report() for policy in reported},
        **all_games.report(),
        "policies": {policy: policies[policy].report() for policy in reported},
        "splits": {
            split: {
                **group.report(),
                "policies": {policy: pairs[split, policy].report() for policy in reported},
            }
            for split, group in groups.items()
        },
    }

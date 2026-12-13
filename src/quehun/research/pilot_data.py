"""Audited, in-memory Mortal demonstrations for the offline supervised pilot."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import cache, dataset, features
from .lineups import MIXED, lineup
from .pace import LowImpact


@dataclass(frozen=True)
class Samples:
    """One policy and split. Seed, seat and raw points are evaluation metadata."""

    states: np.ndarray
    actions: np.ndarray
    offsets: np.ndarray
    choice: np.ndarray
    rank: np.ndarray
    score: np.ndarray
    games: int
    seeds: frozenset[int]
    seed: np.ndarray
    seat: np.ndarray
    current_score: np.ndarray

    def __len__(self) -> int:
        return len(self.choice)

    def batch(self, indices: np.ndarray) -> tuple[np.ndarray, ...]:
        """Return writable copies with zero padding and True for each legal action.

        The first three outputs are model inputs. The rest are the local choice
        index, observed final rank (1..4) and observed absolute final points.
        """
        idx = np.asarray(indices)
        if idx.ndim != 1 or idx.size == 0 or idx.dtype.kind not in "iu":
            raise ValueError("批次索引必须为非空一维整数数组")
        if np.any(idx < 0) or np.any(idx >= len(self)):
            raise ValueError("批次索引越界")
        idx = idx.astype(np.intp, copy=False)
        start = self.offsets[idx]
        lengths = self.offsets[idx + 1] - start
        columns = np.arange(lengths.max())
        mask = columns < lengths[:, None]
        positions = np.where(mask, start[:, None] + columns, 0)
        actions = self.actions[positions]
        actions[~mask] = 0
        return self.states[idx], actions, mask, self.choice[idx], self.rank[idx], self.score[idx]


def _reports(audit: dict, report: dict, split: str, policy: str) -> tuple[dict, bytes]:
    """Bind the two M5 reports to one source group before opening any game."""
    try:
        group = audit["splits"][split]["policies"][policy]
        origin = json.dumps(audit["sources"][policy], sort_keys=True).encode()
        if (
            type(audit["audit_version"]) is not int
            or audit["audit_version"] != 1
            or audit["replay"] is not True
            or audit["matched_runs"] is not True
            or report["matched_audit"] is not True
            or type(report["cache_version"]) is not int
            or report["cache_version"] != cache.CACHE_VERSION
            or report["feature_version"] != features.FEATURE_VERSION
            or report["encoder_sha256"] != cache._ENCODER
            or report["split"] != split
            or report["policy"] != policy
            or report["source_sha256"] != group["sha256"]
            or type(report["sha256"]) is not str
            or any(type(report[k]) is not int for k in ("games", "samples", "actions"))
            or any(type(group[k]) is not int for k in ("games", "samples", "unique_seeds"))
            or group["games"] != group["unique_seeds"]
            or group["games"] != report["games"]
            or group["samples"] != report["samples"]
        ):
            raise ValueError("审计和缓存报告的验证状态、来源、版本或数量不符")
    except (KeyError, TypeError) as exc:
        raise ValueError("缺少对应分区和策略的审计或缓存报告") from exc
    return group, hashlib.sha256(origin).digest()


def _inventory(root: Path, target: Path, split: str, policy: str) -> dict:
    plan = cache._plan(root, target, split, policy)
    result = {}
    for path, source in plan.items():
        try:
            stat = path.stat()
        except OSError as exc:
            raise ValueError("训练缓存缺失或不可读") from exc
        result[path] = (source, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return result


def load_samples(
    *,
    root: Path,
    cache_dir: Path,
    audit: dict,
    cache_report: dict,
    split: str,
    policy: str,
    pace: LowImpact | None = None,
) -> Samples:
    """Verify all four seats, then keep only the Mortal choices in this split.

    Each original game and cache is read once. No policy is instantiated and
    the test partition is never opened. Rebuild the offsets after seat filtering
    so each selected label still addresses exactly its own legal action list.
    """
    if split not in ("train", "validation") or policy not in ("mortal", *MIXED):
        raise ValueError("初步训练仅接受训练或验证分区的 Mortal 示范")
    group, origin = _reports(audit, cache_report, split, policy)
    source, target = Path(root).resolve(), Path(cache_dir).resolve()
    files = _inventory(source, target, split, policy)
    if len(files) != group["games"]:
        raise ValueError("实际场数与报告不符")
    raw_digest, feature_digest = hashlib.sha256(), hashlib.sha256()
    rows = moves = 0
    seeds = set()
    columns = {key: [] for key in ("states", "actions", "choice", "rank", "score", "lengths")}
    groups = {key: [] for key in ("seed", "seat", "current_score")}
    for path, (item, *_) in files.items():
        if pace:
            pace.checkpoint()
        game = dataset.load_game(item[0])
        meta = game["meta"]
        seed = meta["seed"]
        if seed in seeds or cache._source_id(meta) != origin:
            raise ValueError("种子重复或对局来源与审计不符")
        seeds.add(seed)
        data, checksum = cache._read(path, cache._reference(game))
        raw_digest.update(bytes.fromhex(game["sha256"]))
        feature_digest.update(checksum)
        rows += len(data.states)
        moves += len(data.actions)
        roles = lineup(policy, seed)
        seats = np.fromiter((row["input"]["seat"] for row in game["samples"]), dtype=np.uint8)
        keep = np.array([role == "mortal" for role in roles])[seats]
        groups["seat"].append(seats[keep])
        groups["seed"].append(np.full(keep.sum(), seed, dtype=np.uint64))
        # The encoded state clips large points. Keep the exact baseline separately.
        groups["current_score"].append(
            np.fromiter((row["input"]["scores"][0] for row in game["samples"]), dtype=np.int64)[keep]
        )
        lengths = np.diff(data.offsets)
        if keep.all():
            select = legal = slice(None)
        else:
            select, legal = keep, np.repeat(keep, lengths)
        columns["lengths"].append(lengths[select])
        columns["actions"].append(data.actions[legal])
        for key in ("states", "choice", "rank", "score"):
            columns[key].append(getattr(data, key)[select])
    if (
        rows != group["samples"]
        or moves != cache_report["actions"]
        or raw_digest.hexdigest() != group["sha256"]
        or feature_digest.hexdigest() != cache_report["sha256"]
        or files != _inventory(source, target, split, policy)
    ):
        raise ValueError("原始对局或缓存的内容、数量与报告不一致，或读取期间发生变化")
    if pace:
        pace.checkpoint()

    # Concatenate once per column, releasing its individual game arrays before
    # the next large allocation. Never size an allocation from unverified JSON.
    actions = np.concatenate(columns.pop("actions"))
    states = np.concatenate(columns.pop("states"))
    offsets = np.empty(len(states) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.concatenate(columns.pop("lengths")), dtype=np.int64, out=offsets[1:])
    labels = {k: np.concatenate(parts, dtype=np.int64) for k, parts in columns.items()}
    if not len(states) or offsets[-1] != len(actions):
        raise ValueError("缺少 Mortal 示范或动作偏移不匹配")
    if pace:
        pace.checkpoint()
    meta = {k: np.concatenate(parts) for k, parts in groups.items()}
    return Samples(states, actions, offsets, **labels, games=len(files), seeds=frozenset(seeds), **meta)

"""Per-match, pickle-free caches of visible features and separate observed targets."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
import zlib
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import analysis
from . import dataset, features
from .pace import LowImpact

DEFAULT_CACHE = Path("data/research/cache-v1")
CACHE_VERSION = 1
_ENCODER = hashlib.sha256(
    b"\0".join(Path(m.__file__).read_text(encoding="utf-8").encode() for m in (features, analysis))
).hexdigest()
_ENGINE = version("riichienv")


class CachedGame(NamedTuple):
    """Read-only arrays in source order. Only states and actions are features."""

    states: np.ndarray
    actions: np.ndarray
    offsets: np.ndarray
    choice: np.ndarray
    rank: np.ndarray
    score: np.ndarray


def _plan(root: Path, cache: Path, split: str, policy: str) -> dict[Path, tuple]:
    if split not in ("train", "validation") or policy not in dataset.POLICIES:
        raise ValueError("缓存只接受 train 或 validation 和单一已知策略")
    if root.is_relative_to(cache) or cache.is_relative_to(root):
        raise ValueError("数据和缓存必须使用互不包含的独立目录")
    source, target = root / split, cache / split
    for folder in (source, target):
        if folder.anchor.startswith(("//", "\\\\")) or folder.resolve() != folder:
            raise ValueError("请使用独立的本地分区目录，不能通过链接读写")
    files = {}
    for path in sorted(source.glob(f"{policy}-*.json.gz")):
        if path.resolve() != path or not path.is_file():
            raise ValueError("数据分区包含链接或异常文件")
        stat = path.stat()
        dest = target / (path.name.removesuffix(".json.gz") + ".npz")
        files[dest] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if not files:
        raise ValueError("所选策略和分区没有完整场次")
    for path in target.glob(f"{policy}-*.npz"):
        if path not in files or path.resolve() != path or not path.is_file():
            raise ValueError("缓存分区存在无对应来源的文件或链接，请更换目录")
    return files


def _reference(game: dict) -> dict[str, np.ndarray]:
    rows = game["samples"]
    meta = {
        "cache_version": CACHE_VERSION,
        "feature_version": features.FEATURE_VERSION,
        "encoder_sha256": _ENCODER,
        "riichienv": _ENGINE,
        "numpy": np.__version__,
        "source_sha256": game["sha256"],
        "source": game["meta"],
    }
    counts = [len(row["input"]["actions"]) for row in rows]
    return {
        "metadata": np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype="u1"),
        "offsets": np.cumsum([0, *counts], dtype="<i4"),
        "choice": np.array([row["label"]["action"] for row in rows], dtype="<i4"),
        "rank": np.array([row["label"]["rank"] for row in rows], dtype="<i4"),
        "score": np.array([row["label"]["score"] for row in rows], dtype="<i4"),
    }


def _shapes(ref: dict) -> dict:
    return {
        "states": (len(ref["choice"]), features.STATE_SIZE),
        "actions": (int(ref["offsets"][-1]), features.ACTION_SIZE),
    }


def _digest(arrays: dict) -> bytes:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = arrays[name]
        if name in ("states", "actions") and not (-1 <= a.min() and a.max() <= 1):
            raise ValueError("局面或动作存在非有限值或数值越界")
        h.update(f"{name}:{a.dtype.str}:{a.shape}\0".encode())
        h.update(memoryview(a).cast("B"))
    return h.digest()


def _encode(game: dict, ref: dict, pace: LowImpact | None) -> dict:
    arrays = {k: np.empty(shape, dtype="<f4") for k, shape in _shapes(ref).items()}
    for i, row in enumerate(game["samples"]):
        if pace:
            pace.checkpoint()
        start, end = ref["offsets"][i : i + 2]
        state, actions = features.encode(row["input"])
        if (
            state.shape != (features.STATE_SIZE,)
            or actions.shape != (end - start, features.ACTION_SIZE)
            or state.dtype != np.float32
            or actions.dtype != np.float32
        ):
            raise ValueError("特征形状、动作数量或编码类型有误")
        arrays["states"][i] = state
        arrays["actions"][start:end] = actions
    return {**arrays, **ref}


def _array(archive: zipfile.ZipFile, key: str, shape: tuple, dtype: np.dtype) -> np.ndarray:
    # Check the NPY header against the source *before* allocating. Never
    # deserialize arbitrary objects, even if an archive was replaced.
    member = archive.getinfo(f"{key}.npy")
    with archive.open(member) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("缓存编码版本错误")
        dims, fortran, kind = np.lib.format.read_array_header_1_0(stream)
        if key == "metadata" and dims != shape:
            raise ValueError("缓存版本或来源信息长度与当前对局不符")
        if dims != shape or fortran or kind != dtype:
            raise ValueError("缓存数组形状或类型错误")
        size = int(np.prod(shape)) * dtype.itemsize
        if member.file_size != stream.tell() + size:
            raise ValueError("缓存数组长度错误")
        return np.frombuffer(stream.read(size), dtype=dtype).reshape(shape)


def _read(path: Path, ref: dict) -> tuple[CachedGame, bytes]:
    specs = {k: (v.shape, v.dtype) for k, v in ref.items()}
    specs.update({k: (shape, np.dtype("<f4")) for k, shape in _shapes(ref).items()})
    try:
        with zipfile.ZipFile(path) as archive:
            if sorted(archive.namelist()) != sorted(f"{k}.npy" for k in [*specs, "sha256"]):
                raise ValueError("缓存字段缺失或重复")
            arrays = {key: _array(archive, key, *spec) for key, spec in specs.items()}
            checksum = _array(archive, "sha256", (32,), np.dtype("u1")).tobytes()
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        raise ValueError(f"缓存缺失或损坏，{path.name}") from exc
    if not all(np.array_equal(arrays[k], original) for k, original in ref.items()):
        raise ValueError("缓存版本、规则来源、偏移或标签与对局不一致")
    if _digest(arrays) != checksum:
        raise ValueError("缓存内容摘要不匹配")
    return CachedGame(*(arrays[k] for k in CachedGame._fields)), checksum


def _publish(path: Path, arrays: dict, ref: dict) -> tuple[bool, bytes]:
    checksum = _digest(arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    try:
        with tmp:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                payload = {**arrays, "sha256": np.frombuffer(checksum, dtype="u1")}
                for key, values in payload.items():
                    with archive.open(f"{key}.npy", "w") as stream:
                        np.lib.format.write_array(stream, values, version=(1, 0), allow_pickle=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        if _read(Path(tmp.name), ref)[1] != checksum:
            raise ValueError("写入后的缓存摘要不符")
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if _read(path, ref)[1] != checksum:
                raise ValueError("并发写入的同场缓存不一致") from None
            return False, checksum
        return True, checksum
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def iter_cached_games(
    root: Path | str = dataset.DEFAULT_ROOT,
    *,
    split: str,
    policy: str,
    cache_dir: Path | str = DEFAULT_CACHE,
) -> Iterator[CachedGame]:
    """Check against each original game, without recomputing any features."""
    source, target = Path(root).resolve(), Path(cache_dir).resolve()
    files = _plan(source, target, split, policy)
    for path, game in zip(files, dataset.iter_games(source, split, policy=policy), strict=True):
        yield _read(path, _reference(game))[0]
    if _plan(source, target, split, policy) != files:
        raise ValueError("读取期间原始数据发生变化")


def _verify_audit(
    audit: dict, source: Path, split: str, policy: str, count: int, pace: LowImpact | None
) -> list[str]:
    """Verify the full selected group before creating even its first cache file."""
    try:
        expected = audit["splits"][split]["policies"][policy]
        origin = audit["sources"][policy]
        if (
            type(audit["audit_version"]) is not int
            or audit["audit_version"] != 1
            or audit["replay"] is not True
            or audit["matched_runs"] is not True
            or type(expected["games"]) is not int
            or expected["games"] != count
            or type(expected["samples"]) is not int
            or type(expected["sha256"]) is not str
        ):
            raise ValueError("需要与分区场次匹配的全量重放审计报告")
    except (TypeError, KeyError) as exc:
        raise ValueError("审计报告格式错误") from exc
    digest = hashlib.sha256()
    checked = []
    samples = 0
    for game in dataset.iter_games(source, split, policy=policy):
        meta = {k: v for k, v in game["meta"].items() if k not in {"seed", "split", "decisions"}}
        if json.dumps(origin, sort_keys=True) != json.dumps(meta, sort_keys=True):
            raise ValueError("对局生成版本与审计报告不符")
        checked.append(game["sha256"])
        digest.update(bytes.fromhex(game["sha256"]))
        samples += len(game["samples"])
        if pace:
            pace.checkpoint()
            pace.progress(len(checked), count)
    if (
        len(checked) != count
        or samples != expected["samples"]
        or digest.hexdigest() != expected["sha256"]
    ):
        raise ValueError("分区决策数量或来源摘要与审计报告不符")
    return checked


def build_cache(
    root: Path | str = dataset.DEFAULT_ROOT,
    *,
    split: str,
    policy: str,
    cache_dir: Path | str = DEFAULT_CACHE,
    pace: LowImpact | None = None,
    audit: dict | None = None,
) -> dict:
    """Encode or verify a complete partition, publishing one match at a time."""
    source, target = Path(root).resolve(), Path(cache_dir).resolve()
    files = _plan(source, target, split, policy)
    checked = None
    if audit is not None:
        checked = _verify_audit(audit, source, split, policy, len(files), pace)
        if _plan(source, target, split, policy) != files:
            raise ValueError("审计核对期间原始数据发生变化")
    original, cached = hashlib.sha256(), hashlib.sha256()
    created = samples = actions = 0
    games = dataset.iter_games(source, split, policy=policy)
    for number, (path, game) in enumerate(zip(files, games, strict=True), 1):
        if pace:
            pace.checkpoint()
        if checked is not None and game["sha256"] != checked[number - 1]:
            raise ValueError("缓存期间原始数据与审计结果发生偏差")
        ref = _reference(game)
        if path.exists():
            checksum = _read(path, ref)[1]
        else:
            new, checksum = _publish(path, _encode(game, ref, pace), ref)
            created += new
        original.update(bytes.fromhex(game["sha256"]))
        cached.update(checksum)
        samples += len(ref["choice"])
        actions += int(ref["offsets"][-1])
        if pace:
            pace.checkpoint()
            pace.progress(number, len(files), created)
    if _plan(source, target, split, policy) != files:
        raise ValueError("缓存期间原始数据发生变化")
    return {
        "cache_version": CACHE_VERSION,
        "feature_version": features.FEATURE_VERSION,
        "encoder_sha256": _ENCODER,
        "split": split,
        "policy": policy,
        "games": len(files),
        "created": created,
        "reused": len(files) - created,
        "samples": samples,
        "actions": actions,
        "matched_audit": audit is not None,
        "source_sha256": original.hexdigest(),
        "sha256": cached.hexdigest(),
    }

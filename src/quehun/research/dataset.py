"""Deterministic local self-play. Only seat-visible projections leave the game."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import re
import tempfile
import zlib
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from itertools import islice
from pathlib import Path

from riichienv import ActionType

from ..analysis import KINDS
from ..coach import Coach
from ..game import Game, SeatObservation
from ..game.view import snapshot
from ..mortal.artifacts import POLICY
from .lineups import MIXED, choose_style, lineup
from .pace import LowImpact
from .parallel import LocalPool

VERSION = 1
DEFAULT_ROOT = Path("data/research/v1")
VARIETY_ROOT = Path("data/research/variety-v1")
SPLITS = ("train", "validation", "test")
POLICIES = ("rules", "mortal", *MIXED)
_MODE = "4p-red-half"
_RULES = "GameRule.default_mjsoul"
_MAX_BYTES = 64 * 1024 * 1024
_TILES = frozenset(KINDS) | {"5mr", "5pr", "5sr"}
_MELDS = {"chi": 3, "pon": 3, "daiminkan": 4, "ankan": 4, "kakan": 4}
_RESPONSES = {"none", "chi", "pon", "daiminkan", "ron"}
_TURNS = {"dahai", "tsumo", "reach", "ankan", "kakan", "ryukyoku"}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _int(value, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def split_for_seed(seed: int) -> str:
    """Assign a whole wall to one stable split across policies and invocations."""
    _require(_int(seed, 0, 2**64 - 1), "种子必须为 64 位无符号整数")
    key = hashlib.sha256(f"quehun/m5/{seed}".encode("ascii")).digest()
    bucket = int.from_bytes(key[:8], "big") % 10
    return "train" if bucket < 8 else "validation" if bucket == 8 else "test"


def visible_input(obs: SeatObservation) -> dict:
    """Project the current seat's decision without policy or final-result data."""
    seat = obs.player_id
    events = obs.events
    if any(e["type"] in ("end_kyoku", "end_game", "hora", "ryukyoku") for e in events):
        raise ValueError("不能从已结算的局面采样")
    opening = next(e for e in events if e["type"] == "start_kyoku")
    view = snapshot(events, seat, obs.scores, obs.riichi_sticks, "playing", obs)
    order = [(seat + n) % 4 for n in range(4)]
    players = [view["players"][i] for i in order]
    declared = {e["actor"] for e in events if e["type"] == "reach"}
    accepted = {e["actor"] for e in events if e["type"] == "reach_accepted"}
    last = view["last_discard"]
    actions = []
    for raw, action in zip(obs.legal_actions(), view["actions"], strict=True):
        kind = action["type"]
        if kind == "hora":
            kind = "tsumo" if raw.action_type == ActionType.TSUMO else "ron"
        actions.append(
            {
                "type": kind,
                "tile": action["tile"],
                "consumed": action["consumed"],
                "slot": action["slot"],
                "tsumogiri": action["tsumogiri"],
            }
        )

    # Use an explicit allowlist even for public objects. Future view changes
    # (labels, additional debug state) must not expand this feature contract.
    return {
        "seat": seat,
        "seat_wind": "ESWN"[(seat - view["dealer"]) % 4],
        "round_wind": opening["bakaze"],
        "kyoku": opening["kyoku"],
        "honba": view["honba"],
        "kyotaku": view["kyotaku"],
        "remaining": view["remaining"],
        "indicators": view["dora"],
        "scores": [p["score"] for p in players],
        "rivers": [
            [{"tile": t["tile"], "called": t["called"], "riichi": t["riichi"]} for t in p["river"]]
            for p in players
        ],
        "melds": [[{"type": m["type"], "tiles": m["tiles"]} for m in p["melds"]] for p in players],
        "riichi": [i in declared for i in order],
        "riichi_accepted": [i in accepted for i in order],
        "declaring": view["declaring"],
        "last_discard": {"seat": (last["seat"] - seat) % 4, "tile": last["tile"]} if last else None,
        "hand": view["hand"],
        "drawn": view["drawn"],
        "actions": actions,
    }


def _provenance(policy: str) -> dict:
    files = ["game/__init__.py", "game/view.py", "coach.py", "analysis.py"]
    packages = ["riichienv"]
    if policy == "mortal" or policy in MIXED:
        files += ["mortal/policy.py", "mortal/artifacts.py"]
        packages += ["mjai", "onnxruntime", "numpy"]
    if policy in MIXED:
        files += ["research/lineups.py"]
    digest = hashlib.sha256()
    for name in files:
        source = (Path(__file__).resolve().parents[1] / name).read_text(encoding="utf-8")
        digest.update(name.encode() + b"\0" + source.encode() + b"\0")
    return {
        "version": VERSION,
        "source": "quehun.Game",
        "game_mode": _MODE,
        "rules": _RULES,
        "policy": policy,
        "model_sha256": POLICY.sha256 if policy == "mortal" or policy in MIXED else None,
        "code_sha256": digest.hexdigest(),
        "versions": {"python": platform.python_version(), **{p: version(p) for p in packages}},
    }


def _ranks(scores: list[int]) -> list[int]:
    order = sorted(range(4), key=lambda seat: (-scores[seat], seat))
    return [order.index(seat) + 1 for seat in range(4)]


def _simulate(seed: int, policy: str, pace: LowImpact | None = None) -> list[dict]:
    roles = lineup(policy, seed)
    use_model = "mortal" in roles
    coach = Coach("auto" if use_model else "rules")
    if use_model and coach.model is None:
        raise RuntimeError("Mortal 模型不可用，禁止降级采样")
    rules = Coach("rules") if policy in MIXED else coach
    rows = []

    def choose(obs: SeatObservation) -> int:
        if pace:
            pace.checkpoint()
        features = visible_input(obs)
        role = roles[obs.player_id]
        if role in ("caller", "closed"):
            index = choose_style(role, obs)
        else:
            index = (coach if role == "mortal" else rules).choose(obs)
        if coach.fallbacks or (use_model and coach.model is None):
            raise RuntimeError("Mortal 推理发生降级，整场作废")
        rows.append({"input": features, "label": {"action": index}})
        return index

    # Game calls choose only when more than one action is legal. Seat zero
    # uses the public play API, the other three use the same callback.
    game = Game(seed, choose, human=0)
    for _ in range(4000):
        if game.phase == "game_end":
            break
        if game.phase == "round_end":
            game.next_round()
        else:
            game.play(choose(game.obs))
    else:
        raise RuntimeError("对局未在上限内结束")
    scores = [p["score"] for p in game.view()["players"]]
    ranks = _ranks(scores)
    for row in rows:
        seat = row["input"]["seat"]
        row["label"].update(rank=ranks[seat], score=scores[seat])
    return rows


_INPUT_KEYS = {
    "seat",
    "seat_wind",
    "round_wind",
    "kyoku",
    "honba",
    "kyotaku",
    "remaining",
    "indicators",
    "scores",
    "rivers",
    "melds",
    "riichi",
    "riichi_accepted",
    "declaring",
    "last_discard",
    "hand",
    "drawn",
    "actions",
}
_ACTION_KEYS = {"type", "tile", "consumed", "slot", "tsumogiri"}


def _keys(obj, keys: set[str]) -> None:
    _require(type(obj) is dict and obj.keys() == keys, "记录字段缺失或含额外字段")


def _list(value, low: int, high: int) -> None:
    _require(type(value) is list and low <= len(value) <= high, "列表类型或长度有误")


def _is_tile(value) -> bool:
    return type(value) is str and value in _TILES


def _tiles(values, low: int, high: int) -> None:
    _list(values, low, high)
    _require(all(map(_is_tile, values)), "存在未公开、未知或非法牌码")


def _score(points) -> bool:
    return _int(points, -1_000_000, 1_000_000) and points % 100 == 0


def _group(kind: str, tiles: list[str]) -> None:
    _require(type(kind) is str and kind in _MELDS, "副露类型有误")
    _tiles(tiles, _MELDS[kind], _MELDS[kind])
    faces = sorted(KINDS[t[:2]] for t in tiles)
    if kind == "chi":
        a, b, c = faces
        _require(c < 27 and a // 9 == c // 9 and a + 1 == b == c - 1, "吃牌顺子不成立")
    else:
        _require(faces[0] == faces[-1], "碰杠牌面不一致")


def _check_table(f: dict) -> None:
    for key in ("rivers", "melds", "riichi", "riichi_accepted", "scores"):
        _list(f[key], 4, 4)
    _require(
        all(map(_score, f["scores"])) and sum(f["scores"]) + 1000 * f["kyotaku"] == 100000,
        "当前点数与供托不符",
    )
    _require(type(f["declaring"]) is bool, "宣言牌状态有误")
    visible = f["hand"] + f["indicators"]
    taken, opened = [], []
    for seat in range(4):
        river, melds = f["rivers"][seat], f["melds"][seat]
        _list(river, 0, 70)
        _list(melds, 0, 4)
        announced, accepted = f["riichi"][seat], f["riichi_accepted"][seat]
        _require(
            type(announced) is bool and type(accepted) is bool and (not accepted or announced),
            "立直成立状态有误",
        )
        markers = 0
        for discard in river:
            _keys(discard, {"tile", "called", "riichi"})
            _require(
                _is_tile(discard["tile"])
                and type(discard["called"]) is bool
                and type(discard["riichi"]) is bool,
                "河牌记录有误",
            )
            markers += discard["riichi"]
            (taken if discard["called"] else visible).append(discard["tile"])
        _require(markers + (seat == 0 and f["declaring"]) == int(announced), "宣言与牌河不符")
        for meld in melds:
            _keys(meld, {"type", "tiles"})
            _group(meld["type"], meld["tiles"])
            visible.extend(meld["tiles"])
            if meld["type"] != "ankan":
                opened.append(meld["tiles"])
                _require(not announced, "副露后不能立直")
    _require(
        len(taken) == len(opened) and Counter(taken) <= Counter(t for group in opened for t in group),
        "被鸣牌与副露不符",
    )
    for face, count in Counter(visible).items():
        maximum = 1 if face.endswith("r") else 3 if face.startswith("5") else 4
        _require(count <= maximum, "可见牌中出现过量牌或重复赤五")
    last = f["last_discard"]
    if last is not None:
        _keys(last, {"seat", "tile"})
        _require(_int(last["seat"], 1, 3), "来牌座位有误")
        river = f["rivers"][last["seat"]]
        _require(
            river and not river[-1]["called"] and river[-1]["tile"] == last["tile"], "来牌与河牌不符"
        )


def _after_call(f: dict) -> set[int]:
    """Enumerate slots allowed after chi or pon, including same-suit kuikae."""
    _require(f["melds"][0], "未摸牌切牌缺少副露")
    meld = f["melds"][0][-1]
    _require(meld["type"] in {"pon", "chi"}, "副露后缺少岭上牌")
    faces = sorted(KINDS[t[:2]] for t in meld["tiles"])
    banned = {faces[0]}
    if meld["type"] == "chi":
        left = f["rivers"][3]
        _require(left and left[-1]["called"] and left[-1]["tile"] in meld["tiles"], "吃牌来源有误")
        called = KINDS[left[-1]["tile"][:2]]
        banned = {called}
        if called == faces[0] and faces[-1] % 9 < 8:
            banned.add(faces[-1] + 1)
        if called == faces[-1] and faces[0] % 9 > 0:
            banned.add(faces[0] - 1)
    return {i for i, t in enumerate(f["hand"]) if KINDS[t[:2]] not in banned}


def _check_actions(f: dict) -> None:
    actions, hand, drawn, last = f["actions"], f["hand"], f["drawn"], f["last_discard"]
    _list(actions, 2, 128)
    effective = len(hand) + 3 * len(f["melds"][0])
    response = effective == 13
    _require(
        effective in (13, 14) and (not response or drawn is None) and (response or last is None),
        "手牌张数与决策窗口不符",
    )
    _require(drawn is None or drawn == hand[-1], "摸牌必须是手牌末张")
    _require(not f["declaring"] or drawn is not None, "立直宣言必须处于本人摸牌后的切牌窗口")
    slots = set()
    kinds = []
    for action in actions:
        _keys(action, _ACTION_KEYS)
        kind, tile, used = action["type"], action["tile"], action["consumed"]
        slot, tsumo = action["slot"], action["tsumogiri"]
        _require(type(kind) is str and kind in (_RESPONSES if response else _TURNS), "动作类型有误")
        kinds.append(kind)
        _require(tile is None if kind in {"none", "reach", "ryukyoku"} else _is_tile(tile), "动作牌有误")
        _require(type(tsumo) is bool, "摸切标记有误")
        _tiles(used, 0, 4)
        if kind == "dahai":
            _require(
                _int(slot, 0, len(hand) - 1) and slot not in slots and hand[slot] == tile,
                "切牌位置重复或无效",
            )
            slots.add(slot)
            _require(tsumo == (drawn is not None and slot == len(hand) - 1), "摸切标记和位置不符")
        else:
            _require(slot is None and not tsumo, "非切牌动作含切牌信息")
        if kind in _MELDS:
            _group(kind, used if kind == "ankan" else [tile, *used])
            if kind == "kakan":
                _require(
                    tile in hand
                    and any(
                        m["type"] == "pon" and sorted(m["tiles"]) == sorted(used) for m in f["melds"][0]
                    ),
                    "加杠与原碰牌不符",
                )
            else:
                _require(Counter(used) <= Counter(hand), "鸣牌消耗了手牌以外的牌")
            if kind == "ankan":
                _require(tile[:2] == used[0][:2], "暗杠牌面不符")
        else:
            _require(not used, "非鸣牌动作不能消耗牌")
        if kind in {"chi", "pon", "daiminkan"}:
            _require(not f["riichi"][0], "立直后不能吃、碰或明杠")
            _require(
                last and last["tile"] == tile and (kind != "chi" or last["seat"] == 3), "鸣牌来源不符"
            )
        if kind == "reach":
            _require(
                drawn is not None
                and not f["riichi"][0]
                and all(m["type"] == "ankan" for m in f["melds"][0]),
                "立直动作必须在未宣言的门清摸牌窗口",
            )
        if kind == "ron" and last:
            _require(tile == last["tile"], "荣和牌不符")
        if kind == "tsumo":
            _require(tile == drawn, "自摸牌不符")
    if response:
        _require(kinds.count("none") == 1, "响应窗口必须含过")
    elif f["declaring"]:
        _require(
            not f["riichi_accepted"][0] and drawn is not None and len(slots) == len(actions),
            "立直宣言牌窗口有误",
        )
    elif drawn is None:
        _require(len(slots) == len(actions) and slots == _after_call(f), "食替限制与可切位置不符")
    else:
        legal = {len(hand) - 1} if f["riichi_accepted"][0] else set(range(len(hand)))
        _require(slots == legal, "合法切牌动作缺失或越界")


def validate_input(data: dict) -> None:
    """Check a non-forced projection without looking at any hidden information."""
    _keys(data, _INPUT_KEYS)
    _require(_int(data["seat"], 0, 3) and _int(data["kyoku"], 1, 4), "座位或局号有误")
    _require(
        data["seat_wind"] == "ESWN"[(data["seat"] - data["kyoku"] + 1) % 4]
        and data["round_wind"] in tuple("ESWN"),
        "风位有误",
    )
    _require(
        _int(data["honba"], 0, 255) and _int(data["kyotaku"], 0, 100) and _int(data["remaining"], 0, 70),
        "牌局计数有误",
    )
    _tiles(data["hand"], 1, 14)
    _tiles(data["indicators"], 1, 5)
    _check_table(data)
    _check_actions(data)


_META_KEYS = {
    "version",
    "source",
    "game_mode",
    "rules",
    "policy",
    "model_sha256",
    "code_sha256",
    "versions",
    "seed",
    "split",
    "decisions",
}


def _validate_game(meta: dict, rows: list[dict]) -> None:
    _keys(meta, _META_KEYS)
    _require(
        _int(meta["version"], VERSION, VERSION)
        and meta["source"] == "quehun.Game"
        and meta["game_mode"] == _MODE
        and meta["rules"] == _RULES,
        "数据版本或对局来源不匹配",
    )
    _require(
        meta["policy"] in POLICIES and meta["split"] == split_for_seed(meta["seed"]),
        "策略或整场分区有误",
    )
    mortal = meta["policy"] == "mortal" or meta["policy"] in MIXED
    _require(meta["model_sha256"] == (POLICY.sha256 if mortal else None), "模型指纹有误")
    _require(
        type(meta["code_sha256"]) is str and re.fullmatch("[0-9a-f]{64}", meta["code_sha256"]),
        "生成代码指纹有误",
    )
    packages = {"python", "riichienv"}
    if mortal:
        packages.update(("mjai", "numpy", "onnxruntime"))
    _keys(meta["versions"], packages)
    _require(
        all(
            type(v) is str and re.fullmatch(r"[0-9]+[a-zA-Z0-9.+-]{0,60}", v)
            for v in meta["versions"].values()
        ),
        "运行版本有误",
    )
    _list(meta["decisions"], 4, 4)
    _require(all(_int(n, 1, 20000) for n in meta["decisions"]), "四家决策计数有误")
    _list(rows, 4, 20000)
    counts = [0] * 4
    outcomes = {}
    for index, row in enumerate(rows):
        try:
            _keys(row, {"input", "label"})
            f, label = row["input"], row["label"]
            validate_input(f)
            _keys(label, {"action", "rank", "score"})
            _require(
                _int(label["action"], 0, len(f["actions"]) - 1)
                and _int(label["rank"], 1, 4)
                and _score(label["score"]),
                "训练标签有误",
            )
            seat = f["seat"]
            result = (label["score"], label["rank"])
            _require(outcomes.setdefault(seat, result) == result, "同座位终局标签不一致")
            counts[seat] += 1
        except ValueError as exc:
            raise ValueError(f"样本 {index} 无效，{exc}") from exc
    _require(counts == meta["decisions"], "整场决策计数不匹配")
    scores = [outcomes[i][0] for i in range(4)]
    _require(
        sum(scores) == 100000 and _ranks(scores) == [outcomes[i][1] for i in range(4)],
        "终局点数或同分顺位有误",
    )


def _encoded(meta: dict, samples: list[dict]) -> tuple[bytes, str]:
    payload = json.dumps(
        {"meta": meta, "samples": samples}, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    # Append the final sorted key without serializing every feature again.
    return payload[:-1] + b',"sha256":"' + digest.encode("ascii") + b'"}', digest


def _filename(policy: str, seed: int) -> str:
    return f"{policy}-{seed:020d}.json.gz"


def load_game(path: Path | str) -> dict:
    """Read exactly one canonical, verified game at its assigned location."""
    path = Path(path)
    try:
        with gzip.open(path, "rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        _require(len(raw) <= _MAX_BYTES, "单场解压后体积过大")
        game = json.loads(raw)
        _keys(game, {"meta", "samples", "sha256"})
        meta, rows = game["meta"], game["samples"]
        # Byte equality rejects duplicate JSON keys, noncanonical numbers and
        # trailing data in addition to checking the payload digest.
        _require(raw == _encoded(meta, rows)[0], "校验摘要或规范编码不匹配")
        _validate_game(meta, rows)
        _require(
            path.parent.name == meta["split"] and path.name == _filename(meta["policy"], meta["seed"]),
            "文件名或整场分区与内容不一致",
        )
    except (ValueError, EOFError, OSError, zlib.error, RecursionError) as exc:
        raise ValueError(f"无法加载 {path}，{exc}") from exc
    return game


def iter_games(root: Path | str, split: str, *, policy: str | None = None) -> Iterator[dict]:
    """Read one verified game at a time in stable policy and seed order."""
    _require(split in SPLITS and (policy is None or policy in POLICIES), "未知分区或策略")
    pattern = "*.json.gz" if policy is None else f"{policy}-*.json.gz"
    signatures = {}
    for path in sorted((Path(root) / split).glob(pattern)):
        game = load_game(path)
        meta = game["meta"]
        signature = (meta["code_sha256"], meta["versions"])
        _require(
            signatures.setdefault(meta["policy"], signature) == signature, "同一策略混用了不同生成版本"
        )
        yield game


def iter_samples(root: Path | str, split: str, *, policy: str | None = None) -> Iterator[dict]:
    """Yield only input/label pairs. Never expose seeds or future metadata as features."""
    for game in iter_games(root, split, policy=policy):
        yield from game["samples"]


def _publish(path: Path, raw: bytes) -> bool:
    """Publish without overwriting a concurrently completed game."""
    _require(len(raw) <= _MAX_BYTES, "单场数据过大")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".game-", suffix=".tmp", delete=False)
    try:
        with temp:
            with gzip.GzipFile(filename="", mode="wb", fileobj=temp, compresslevel=4, mtime=0) as stream:
                stream.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            return False
        return True
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _one_game(
    seed: int, *, root: Path, source: dict, pace: LowImpact | None = None
) -> tuple[str, int, str, bool]:
    split = split_for_seed(seed)
    path = root / split / _filename(source["policy"], seed)
    try:
        expected = {**source, "seed": seed, "split": split}
        digest = None
        if not path.exists():
            rows = _simulate(seed, source["policy"], pace)
            counts = Counter(row["input"]["seat"] for row in rows)
            meta = {**expected, "decisions": [counts[i] for i in range(4)]}
            _validate_game(meta, rows)
            raw, digest = _encoded(meta, rows)
            if _publish(path, raw):
                return split, len(rows), digest, True
        game = load_game(path)
        _require(
            all(game["meta"][k] == v for k, v in expected.items()),
            "既有对局生成版本不同，请使用另一个目录",
        )
        _require(digest is None or digest == game["sha256"], "并发生成的同一场对局摘要不一致")
        return split, len(game["samples"]), game["sha256"], False
    except Exception as exc:
        raise RuntimeError(f"seed={seed} 对局未写入，{exc}") from exc


def _ordered_games(run, seeds: range, workers: int) -> Iterator[tuple[str, int, str, bool]]:
    """Keep a bounded queue so a failed model cannot launch the whole remaining run."""
    if workers == 1:
        yield from map(run, seeds)
        return
    iterator = iter(seeds)
    with ProcessPoolExecutor(workers) as pool:
        pending = deque(pool.submit(run, seed) for seed in islice(iterator, 2 * workers))
        while pending:
            yield pending.popleft().result()
            seed = next(iterator, None)
            if seed is not None:
                pending.append(pool.submit(run, seed))


def _limited_game(seed: int, pace: LowImpact, *, root: Path, source: dict):
    result = _one_game(seed, root=root, source=source, pace=pace)
    pace.checkpoint(rest=result[3])
    return result


def build_dataset(
    root: Path | str = DEFAULT_ROOT,
    *,
    first_seed: int = 0,
    seeds: int = 1,
    policy: str = "rules",
    workers: int = 1,
    pace: LowImpact | None = None,
    pool: LocalPool | None = None,
) -> dict:
    """Build or resume a consecutive seed range. One independent file per game."""
    _require(policy in POLICIES, "未知本地策略")
    if policy in MIXED:
        _require(
            Path(root).resolve() != DEFAULT_ROOT.resolve(),
            "混合阵容请使用独立目录，如 --root data/research/variety-v1",
        )
    _require(
        _int(first_seed, 0, 2**64 - 1) and _int(seeds, 1, 2**64 - first_seed),
        "需要至少一个有效的 64 位无符号种子",
    )
    _require(type(workers) is int and workers > 0, "进程数必须是正整数")
    _require(pace is None or workers == 1, "低负载模式只允许单进程，请去掉 --workers 或指定为 1")
    _require(pool is None or (workers == 1 and pace is None), "限速并行不能与其他进程设置混用")
    source = _provenance(policy)
    run = partial(_one_game, root=Path(root), source=source, pace=pace)
    splits = {name: {"games": 0, "samples": 0} for name in SPLITS}
    digest = hashlib.sha256()
    created = 0
    seed_range = range(first_seed, first_seed + seeds)
    if pool is not None:
        limited = partial(_limited_game, root=Path(root), source=source)
        outputs = pool.map(limited, seed_range)
    else:
        outputs = _ordered_games(run, seed_range, min(seeds, workers))
    for finished, (split, count, checksum, new) in enumerate(outputs, start=1):
        created += new
        digest.update(bytes.fromhex(checksum))
        splits[split]["games"] += 1
        splits[split]["samples"] += count
        if pace:
            pace.checkpoint(rest=new and finished < seeds)
            pace.progress(finished, seeds, created)
        if pool is not None:
            pool.progress(finished, seeds, created)
    return {
        **source,
        "first_seed": first_seed,
        "games": seeds,
        "created": created,
        "reused": seeds - created,
        "samples": sum(v["samples"] for v in splits.values()),
        "splits": splits,
        "sha256": digest.hexdigest(),
    }

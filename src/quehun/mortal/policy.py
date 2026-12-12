"""Play only from a seat's visible MJAI prefix and RiichiEnv's legal actions."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import POLICY, TENPAI, ModelError, model_dir

if TYPE_CHECKING:
    from riichienv import Action, Observation

_RED_FIVES = {16: 34, 52: 35, 88: 36}
_LOG = logging.getLogger(__name__)


def _action_index(action: Action) -> int:
    """RiichiEnv's action codes differ from Mortal's 46 outputs, even for red fives."""
    from riichienv import ActionType as A

    kind = action.action_type
    if kind == A.DISCARD:
        return _RED_FIVES.get(action.tile, action.tile // 4)
    if kind == A.CHI:
        # The discarded tile can occupy the low, middle or high position.
        return 38 + sum(t // 4 < action.tile // 4 for t in action.consume_tiles)
    mapping = {
        A.RIICHI: 37,
        A.PON: 41,
        A.DAIMINKAN: 42,
        A.ANKAN: 42,
        A.KAKAN: 42,
        A.RON: 43,
        A.TSUMO: 43,
        A.KYUSHU_KYUHAI: 44,
        A.PASS: 45,
    }
    if kind not in mapping:
        raise ModelError("当前动作不属于四麻模型。")
    return mapping[kind]


def _seat_prefix(obs: Observation) -> list[dict]:
    """Keep only this hand, sanitizing private tiles before the native encoder sees them."""
    events = obs.events
    start = next((i for i in reversed(range(len(events))) if events[i]["type"] == "start_kyoku"), None)
    if start is None:
        raise ModelError("缺少本局起手信息，无法重建模型输入。")
    player = obs.player_id
    prefix = events[start:]
    hands = prefix[0]["tehais"]
    if not 0 <= player < 4 or len(hands) != 4 or len(hands[player]) != 13 or "?" in hands[player]:
        raise ModelError("本局四人起手信息不完整。")
    prefix[0] = {
        **prefix[0],
        "tehais": [hands[player] if i == player else ["?"] * 13 for i in range(4)],
    }
    for i, event in enumerate(prefix):
        if event["type"] == "tsumo" and event["actor"] != player:
            prefix[i] = {**event, "pai": "?"}
        if event["type"] in ("hora", "ryukyoku", "end_kyoku", "end_game"):
            raise ModelError("本局已结算，无法决策。")
    return prefix


class MortalPolicy:
    """Load verified weights once. Each evaluation rebuilds a fresh, private player state."""

    def __init__(self, directory: Path | str | None = None):
        directory = model_dir() if directory is None else Path(directory)
        data = POLICY.load(directory)
        try:
            import numpy as np
            import onnxruntime as ort
            from mjai.mlibriichi.state import PlayerState
        except (ImportError, OSError) as exc:
            raise ModelError("请先安装 requirements-model.txt 中的可选依赖。") from exc
        self._np = np
        self._state_type = PlayerState
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        def session(weights: bytes):
            return ort.InferenceSession(
                weights, sess_options=options, providers=["CPUExecutionProvider"]
            )

        self._policy = session(data)
        self._tenpai = None
        if (directory / TENPAI.filename).is_file():
            try:
                self._tenpai = session(TENPAI.load(directory))
            except Exception:
                _LOG.warning("听牌模型不可用，继续使用动作模型。", exc_info=True)

    def _encode_state(self, obs: Observation):
        events = _seat_prefix(obs)
        state = self._state_type(obs.player_id)
        for event in events:
            state.update(json.dumps(event, separators=(",", ":")))
        # Refuse stale or truncated hand prefixes, even if a discard could still be scored.
        hand = obs.hand
        counts = [0] * 34
        for tile in hand:
            counts[tile // 4] += 1
        if counts != state.tehai or state.akas_in_hand != [red in hand for red in _RED_FIVES]:
            raise ModelError("当前手牌与局面记录不一致。")
        return state

    def _evaluate(self, state, indices: list[int], *, kan: bool = False):
        features, mask = state.encode_obs(3, kan)
        if not indices or not all(mask[i] for i in indices):
            raise ModelError("模型与本局规则可选动作不一致。")
        # Restrict the dueling head's advantage normalization to engine-legal moves.
        legal = self._np.zeros(46, dtype=bool)
        legal[indices] = True
        values = self._policy.run(["q"], {"obs": features[None], "mask": legal[None]})[0][0]
        if not all(math.isfinite(values[i]) for i in indices):
            raise ModelError("模型返回了无效动作分数。")
        return values

    def rank(self, obs: Observation) -> list[tuple[int, float]]:
        """Return (original legal-action index, unitless Q value), best first."""
        state = self._encode_state(obs)
        actions = obs.legal_actions()
        indices = [_action_index(action) for action in actions]
        values = self._evaluate(state, indices)
        # Mortal first chooses whether to kan. Only a second pass chooses among kan tiles.
        kan_tiles = [
            action.tile // 4 for action, index in zip(actions, indices, strict=True) if index == 42
        ]
        kan_q = self._evaluate(state, kan_tiles, kan=True) if len(set(kan_tiles)) > 1 else None

        def order(i: int) -> tuple:
            action = actions[i]
            code = indices[i]
            detail = kan_q[action.tile // 4] if code == 42 and kan_q is not None else 0.0
            # Equivalent copies share one Q value. Prefer tsumogiri and calls using the red five.
            return (
                float(values[code]),
                float(detail),
                code < 37 and action.tile == obs.drawn_tile,
                any(t in _RED_FIVES for t in action.consume_tiles),
            )

        ranked = sorted(range(len(actions)), key=order, reverse=True)
        return [(i, float(values[indices[i]])) for i in ranked]

    def tenpai(self, obs: Observation) -> dict | None:
        """Relative seats are shimocha, toimen, kamicha. Waits do not equal deal-in risk."""
        if self._tenpai is None:
            return None
        features, _ = self._encode_state(obs).encode_obs(3, False)
        shapes = {"tenpai": (1, 3), "waits": (1, 3, 34), "any_wait": (1, 34)}
        predictions = self._tenpai.run(list(shapes), {"obs": features[None]})
        result = {}
        for name, x in zip(shapes, predictions, strict=True):
            if x.shape != shapes[name] or not self._np.all((x >= 0) & (x <= 1)):
                raise ModelError("听牌模型返回了无效概率。")
            result[name] = x[0].tolist()
        return result

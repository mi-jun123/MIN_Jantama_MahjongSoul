"""Local four-player hanchan. All policy calls see just their own seat."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy, deepcopy

from riichienv import GameRule, Observation, RiichiEnv

from .view import describe_actions, snapshot, tile, tile_name

__all__ = ["Game", "SeatObservation", "describe_actions", "tile", "tile_name"]


class SeatObservation:
    """A RiichiEnv observation with the current hand's masked MJAI prefix.

    RiichiEnv 0.4.12 delivers events *since the last observation of this seat*.
    Keep that delta accessible via new_events(), but give stateless models the
    whole current hand in .events. Do not retain an environment reference here.
    """

    def __init__(self, raw: Observation, history: list[dict]):
        self._raw = raw
        self.events = history

    def __getattr__(self, name):
        return getattr(self._raw, name)


def _index(index: int, count: int) -> int:
    # In Python False and -1 would otherwise select legitimate list items.
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("动作编号无效，当前局面没有这个选择")
    return index


class Game:
    """Advance through AI turns until a choice, a hand result, or game end."""

    def __init__(
        self,
        seed: int,
        choose: Callable[[SeatObservation], int],
        human: int = 0,
    ):
        if type(human) is not int or human not in range(4):
            raise ValueError("座位编号必须在 0 到 3 之间")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("种子必须是 64 位无符号整数")
        self.human = human
        self._choose = choose
        self._env = RiichiEnv(
            game_mode="4p-red-half",
            rule=GameRule.default_mjsoul(),
            seed=seed,
            validate_actions=True,
        )
        self._histories: list[list[dict]] = [[] for _ in range(4)]
        self._active: dict[int, SeatObservation] = {}
        self._result: dict | None = None
        self.phase = "playing"
        self._observe(self._env.reset(seed=seed))
        self._advance()

    @property
    def obs(self) -> SeatObservation | None:
        return self._active.get(self.human) if self.phase == "playing" else None

    def fork(self) -> Game:
        """Checkpoint the table before a request, keeping the same policy.

        The clone includes the real hidden wall. It must not be passed to a
        policy, either for choosing actions or for estimating hypothetical EVs.
        Observations, completed results and history prefixes are replaced,
        never mutated, when a branch advances.
        """
        branch = copy(self)
        branch._env = self._env.clone()
        branch._active = self._active.copy()
        branch._histories = self._histories.copy()
        return branch

    def _observe(self, raw: dict[int, Observation]):
        self._active.clear()
        for seat, obs in raw.items():
            events = self._histories[seat].copy()
            for event in obs.events:
                if event["type"] == "start_kyoku":
                    events = [{"type": "start_game"}]
                events.append(event)
            self._histories[seat] = events
            self._active[seat] = SeatObservation(obs, events)

    def _hand_id(self) -> tuple[int, int, int]:
        return self._env.round_wind, self._env.kyoku_idx, self._env.honba

    def _step(self, human_index: int | None = None):
        actions = {}
        for seat, obs in sorted(self._active.items()):
            legal = obs.legal_actions()
            index = 0
            if len(legal) > 1:
                index = human_index if seat == self.human else self._choose(obs)
            actions[seat] = legal[_index(index, len(legal))]

        before = self._hand_id()
        following = self._env.step(actions)
        finished = self._env.done()
        if finished or before != self._hand_id():
            # step() may already have dealt the next hand. Drain this seat's
            # remaining public events once and freeze at end_kyoku, inclusive.
            human = following.get(self.human)
            if human is None:
                human = self._env.get_observation(self.human)
            events = self._histories[self.human] + human.events
            end = next(i for i, e in enumerate(events) if e["type"] == "end_kyoku")
            self.phase = "game_end" if finished else "round_end"
            self._result = snapshot(
                events[: end + 1],
                self.human,
                self._env.scores(),
                self._env.riichi_sticks,
                self.phase,
            )
            # get_observation consumes a delta, including the next deal when
            # our seat is not first to act. Preserve it until the next choice.
            if not finished and self.human not in following:
                self._histories[self.human] = [{"type": "start_game"}, *events[end + 1 :]]
        self._observe(following)

    def _advance(self):
        # A four-player hand has at most 70 draws and finitely many calls.
        # A stalled native environment must never spin indefinitely.
        for _ in range(512):
            if self.phase != "playing":
                return
            if not self._active:
                raise RuntimeError("对局没有可行动座位")
            if self.obs is not None and len(self.obs.legal_actions()) > 1:
                return
            self._step()
        raise RuntimeError("单局操作次数异常")

    def play(self, index: int):
        if self.obs is None:
            raise ValueError("当前不在可操作阶段")
        _index(index, len(self.obs.legal_actions()))
        self._step(index)
        self._advance()

    def next_round(self):
        if self.phase != "round_end":
            raise ValueError("当前不能进入下一局")
        self.phase = "playing"
        self._result = None
        self._advance()

    def view(self) -> dict:
        if self._result is not None:
            return deepcopy(self._result)
        obs = self.obs
        if obs is None:
            raise RuntimeError("缺少玩家观察状态")
        return snapshot(obs.events, self.human, obs.scores, obs.riichi_sticks, self.phase, obs)

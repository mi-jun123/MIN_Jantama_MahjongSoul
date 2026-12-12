"""Rank only legal actions, then annotate the top candidates with observable facts."""

import logging
import math
from functools import lru_cache
from time import perf_counter

from riichienv import ActionType as T

from .analysis import discards, rules_order, yakuman_hint
from .game import tile, tile_name

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model():
    # Optional dependency: rules-only games must also work on a fresh offline install.
    from .mortal import MortalPolicy

    return MortalPolicy()


def _discard_reason(action, metric, obs, metrics):
    """Explain verifiable trade-offs without claiming to know the network's reasoning."""
    improvements = [(kind, n) for kind, n in metric.improvements if n]
    if metric.shanten == 0:
        discarded = {t // 4 for t in obs.discards[obs.player_id]} | {action.tile // 4}
        furiten = any(k in discarded for k, _ in metric.improvements)
        if not improvements:
            return "牌形已听，但所等的牌都已见到。"
        names = "、".join(tile_name(tile(k * 4 + 1)) for k, _ in improvements)
        fact = f"听 {names}。"
        if furiten:
            fact += "舍牌振听，当前只能自摸。"
    else:
        same = [s.ukeire for s in metrics.values() if s.shanten == metric.shanten]
        if metric.shanten > min(s.shanten for s in metrics.values()):
            fact = "这手会退向听，可对比备选的牌效。"
        elif metric.ukeire < max(same):
            fact = f"同向听下，比最宽选择少 {max(same) - metric.ukeire} 张进张。"
        elif len(improvements) == 0:
            fact = "直接进张均已见到，需要先改良牌形。"
        else:
            fact = f"保留 {len(improvements)} 种有效进张，同向听下进张最宽。"
    if metric.riichi_count:
        fact += f"{metric.risk}。"
    if obs.round_wind >= 1 and obs.kyoku_index % 4 == 3:
        gap = obs.scores[obs.player_id] - min(obs.scores)
        if 0 < gap <= 8000:
            fact += f"仅领先末位 {gap} 点。"
    return fact


def _reason(action, metric, obs, metrics):
    if metric is not None:
        return _discard_reason(action, metric, obs, metrics)
    return {
        T.TSUMO: "自摸可和，按当前手牌结算。",
        T.RON: "这张牌可以荣和。",
        T.RIICHI: "门清听牌可立直。下一步选择宣言牌，立直成立需支付 1,000 点。",
        T.PASS: "放弃本次响应，保留当前牌形。",
        T.PON: "取得一组刻子，碰后还需选择舍牌。",
        T.CHI: "取得一组顺子，吃后还需选择舍牌。",
        T.ANKAN: "暗杠不改变当前门清状态，注意新宝牌带来的风险。",
        T.KAKAN: "在已碰的刻子上加杠，注意抢杠风险。",
        T.DAIMINKAN: "明杠可补摸岭上牌，也会增加宝牌。",
        T.KYUSHU_KYUHAI: "符合九种九牌，可以选择中途流局。",
    }[action.action_type]


class Coach:
    """Per-game selector. Downgrade feedback is explicit and does not alter other sessions."""

    def __init__(self, mode: str = "auto"):
        self.mode = mode
        self.model = None
        self.notice = None
        self.fallbacks = 0
        self.decisions = 0
        if mode == "auto":
            try:
                self.model = load_model()
            except Exception as exc:
                logger.warning("Mortal unavailable: %s", exc)
                self.notice = "本地模型未就绪，本场使用规则策略。"
        elif mode != "rules":
            raise ValueError("未知引擎")

    @property
    def name(self):
        return "Mortal v3" if self.model is not None else "规则策略"

    def _order(self, obs, actions, metrics=None):
        self.decisions += 1
        if self.model is not None:
            try:
                ranked = self.model.rank(obs)
                if (
                    len(ranked) != len(actions)
                    or {idx for idx, _ in ranked} != set(range(len(actions)))
                    or any(type(idx) is not int or not math.isfinite(q) for idx, q in ranked)
                ):
                    raise ValueError("模型未返回合法候选")
                return [idx for idx, _ in ranked], self.name
            except Exception as exc:
                logger.warning("Model fallback: %s", exc)
                self.fallbacks += 1
                self.notice = "本轮部分动作改用规则策略，请以当前建议来源为准。"
        if metrics is None:
            metrics = discards(obs, actions)
        return rules_order(obs, actions, metrics), "规则策略"

    def choose(self, obs) -> int:
        actions = obs.legal_actions()
        if len(actions) == 1:
            return 0
        return self._order(obs, actions)[0][0]

    def advise(self, obs):
        start = perf_counter()
        actions = obs.legal_actions()
        metrics = discards(obs, actions)
        order, source = self._order(obs, actions, metrics)
        candidates, seen = [], set()
        for i in order:
            action = actions[i]
            # Duplicate physical copies share a display slot in the candidate
            # list. Preserve red fives, chi choices and hand-vs-draw in actions.
            key = (
                action.action_type,
                tile(action.tile) if action.tile is not None else None,
                tuple(sorted(tile(t) for t in action.consume_tiles)),
            )
            if key in seen:
                continue
            seen.add(key)
            m = metrics.get(i)
            candidates.append(
                {
                    "index": i,
                    "shanten": m.shanten if m else None,
                    "ukeire": m.ukeire if m else None,
                    "risk": m.risk if m else None,
                }
            )
            if len(candidates) == 3:
                break
        tenpai = None
        if self.model and source == self.name:
            try:
                preds = self.model.tenpai(obs)
                if preds is not None:
                    values = preds["tenpai"]
                    if len(values) != 3 or not all(0 <= p <= 1 for p in values):
                        raise ValueError("无效的听牌概率")
                    tenpai = [round(float(p), 3) for p in values]
            except Exception as exc:
                logger.warning("Skipping tenpai estimates: %s", exc)
                self.notice = (self.notice or "") + "本轮听牌预测不可用，动作建议仍可使用。"

        best = order[0]
        return {
            "index": best,
            "source": source,
            "reason": _reason(actions[best], metrics.get(best), obs, metrics),
            "tenpai": tenpai,
            "yakuman": yakuman_hint(obs),
            "candidates": candidates,
            "ms": round((perf_counter() - start) * 1000, 1),
        }

"""Compare live sidebar decisions with full seat-history Mortal in local hanchan.

Run `python scripts/check_live_mortal.py --first-seed 1 --games 1`.
The native policy advances all four seats. Only the public scoreboard, visible
tiles, own hand and available buttons go into the sidebar. No OCR, HTTP server
or network is used. Check currently legal actions and the discard paired with
riichi. Post-call discards are checked when their actual window occurs. This
is not a playing-strength measurement.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from time import perf_counter

from riichienv import ActionType as A
from riichienv import check_riichi_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quehun import coach, live_mortal  # noqa: E402
from quehun.context import TableContext  # noqa: E402
from quehun.game import Game, tile  # noqa: E402
from quehun.live import ModelCall, ModelDiscard  # noqa: E402
from quehun.mortal.policy import _action_index  # noqa: E402


def _request(obs, actions):
    """Build the same structured input as the sidebar with ideal recognition."""
    types = {a.action_type for a in actions}
    me = obs.player_id
    last = obs.events[-1]
    if last["type"] == "reach" and last["actor"] == me:
        # The sidebar already supplies its declaration discard in the prior
        # decision. RiichiEnv exposes an extra, restricted discard window
        # before setting riichi_declared. Never ask for a free discard here.
        return "pending_reach", None
    if obs.riichi_declared[me]:
        return "own_riichi", None
    if not (types <= {A.DISCARD, A.RIICHI} or types <= {A.PASS, A.CHI, A.PON}):
        return "win_kan_or_draw_offer", None
    melds = obs.melds
    if any(len(m.tiles) != 3 for m in melds[me]):
        return "own_kan", None
    order = [(me + n) % 4 for n in range(4)]
    # RiichiEnv retains claimed discards in a seat's discard history. Use the
    # physical tile only to remove them, then pass nothing but visible faces.
    claimed = {m.called_tile for player in melds for m in player if m.opened}
    discards = obs.discards
    rivers = [[tile(t) for t in discards[i] if t not in claimed] for i in order]
    if max(map(len, rivers)) > 18:
        return "long_river", None
    table = TableContext(
        indicators=list(map(tile, obs.dora_indicators)),
        rivers=rivers,
        river_slots=[list(range(len(row))) for row in rivers],
        riichi=[obs.riichi_declared[i] for i in order],
        melds=[tile(t) for m in reversed(melds[me]) for t in m.tiles],
        seat_wind="ESWN"[(me - obs.oya) % 4],
        round_wind="ESWN"[obs.round_wind],
        kyoku=1 + obs.kyoku_index % 4,
        scores=[obs.scores[i] for i in order],
        remaining=70 - sum(e["type"] == "tsumo" for e in obs.events),
    )
    hand = list(map(tile, obs.hand))
    if A.DISCARD in types:
        drawn = tile(obs.drawn_tile) if obs.drawn_tile is not None else None
        previous = None
        if drawn is None:
            if last["type"] not in ("chi", "pon") or last["actor"] != me:
                return "unknown_draw", None
            previous = hand + last["consumed"]
        entry = ModelDiscard(
            kind="discard",
            hand=hand,
            context=table,
            drawn=drawn,
            previous=previous,
            available=["riichi"] if A.RIICHI in types else [],
        )
        return ("after_call" if previous else "discard"), entry
    if last["type"] != "dahai":
        return "other_reaction", None
    return "reaction", ModelCall(
        kind="call",
        hand=hand,
        context=table,
        offered=last["pai"],
        seat=(last["actor"] - me) % 4,
        in_river=True,
        available=[name for action, name in ((A.CHI, "chi"), (A.PON, "pon")) if action in types],
    )


def _matching_action(entry, result, actions, hand):
    """Check the actual face, including red-five consumption before collapsing Q codes."""
    name = result["decision"]
    if entry.kind == "discard":
        face = result["candidates"][0]["tile"]
        if name == "riichi":
            if face not in set(map(tile, check_riichi_candidates(hand))):
                return None
            return next((a for a in actions if a.action_type == A.RIICHI), None)
        if name == "discard":
            return next(
                (a for a in actions if a.action_type == A.DISCARD and tile(a.tile) == face), None
            )
        return None
    advice = result["advice"]
    if (advice["action"], advice["offered"], advice["seat"]) != (name, entry.offered, entry.seat):
        return None
    if name == "pass":
        return next((a for a in actions if a.action_type == A.PASS), None)
    kind = {"chi": A.CHI, "pon": A.PON}[name]
    for action in actions:
        if action.action_type == kind and tile(action.tile) == entry.offered:
            if sorted(map(tile, action.consume_tiles)) == sorted(advice["consumed"]):
                return action
    return None


def _summary(results):
    count = len(results)
    if not count:
        return {"compared": 0}
    times = sorted(ms for _, _, ms in results)
    legal = sum(code is not None for code, _, _ in results)
    different = sum(code != native for code, native, _ in results)
    return {
        "compared": count,
        "legal": legal,
        "legal_rate": round(legal / count, 4),
        "different_codes": different,
        "agreement_rate": round(1 - different / count, 4),
        "decide_ms": {f"p{q}": round(times[ceil(count * q / 100) - 1], 3) for q in (50, 95)},
    }


def check(first_seed, games):
    policy = coach.load_model()
    compared = defaultdict(list)
    skipped, choices = Counter(), Counter()
    illegal = []
    windows = 0

    def choose(obs):
        nonlocal windows
        windows += 1
        actions = obs.legal_actions()
        try:
            selected = policy.rank(obs)[0][0]
            group, entry = _request(obs, actions)
            if entry is None:
                skipped[group] += 1
                return selected
            start = perf_counter()
            result = live_mortal.decide(entry)
            elapsed = 1000 * (perf_counter() - start)
            if result["engine"] == "rules":
                if "模型不可用" in result["note"]:
                    raise RuntimeError(result["note"])
                skipped[group + "/" + result["note"]] += 1
                return selected
            if result["engine"] != "mortal":
                raise RuntimeError("Unexpected evaluation engine")
            match = _matching_action(entry, result, actions, obs.hand)
            if match is None:
                illegal.append(
                    dict(seed=seed, seat=obs.player_id, window=windows, decision=result["decision"])
                )
            code = _action_index(match) if match is not None else None
            compared[group].append((code, _action_index(actions[selected]), elapsed))
            choices[result["decision"]] += 1
            return selected
        except Exception as exc:
            raise RuntimeError(f"seed={seed}, seat={obs.player_id}, window={windows}") from exc

    for seed in range(first_seed, first_seed + games):
        game = Game(seed=seed, choose=choose)
        while game.phase != "game_end":
            if game.phase == "round_end":
                game.next_round()
            else:
                game.play(choose(game.obs))
    total = [item for group in compared.values() for item in group]
    if windows != len(total) + sum(skipped.values()) or not total:
        raise RuntimeError("Incomplete comparison or no eligible windows")
    return {
        "first_seed": first_seed,
        "games": games,
        "non_forced_windows": windows,
        "skipped": dict(skipped),
        "illegal_windows": illegal,
        "live_choices": dict(choices),
        "groups": {name: _summary(compared[name]) for name in ("discard", "after_call", "reaction")},
        "all": _summary(total),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--games", type=int, default=1)
    args = parser.parse_args()
    if args.first_seed < 0 or args.games < 1 or args.first_seed + args.games > 2**64:
        parser.error("Expected a positive count of unsigned 64-bit seeds")
    report = check(args.first_seed, args.games)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["illegal_windows"]:
        raise SystemExit(1)

"""The public endpoint ranks current legal options and never replays an invented game."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from quehun import live_mortal, server
from quehun.live import ModelCall, ModelDiscard
from quehun.mortal import ModelError, snapshot
from quehun.mortal.artifacts import POLICY, model_dir

API = "/api/live/mortal"
HAND = "1m 3m 4m 7m 9m 1p 3p 4p 9p 5sr 8s 9s P E".split()
TENPAI = "1m 2m 3m 4p 5pr 6p 7m 8m 9m 3s 4s E E N".split()
PON = "1m 2m 3m 1p 2p 3p 6s 7s 4p 4p C C 9m".split()
CHI = "3p 4p 2s 3s 3s 4s 4s 4s 5s 6s 8s 8s 9s".split()
BOARD = {
    "scores": [25000] * 4,
    "remaining": 54,
    "indicators": ["8p"],
    "kyoku": 2,
    "round_wind": "S",
    "seat_wind": "E",
}
DEFENSE = {"rivers": [[], ["1m"], [], []], "riichi": [False, True, False, False]}
CALL = {"kind": "call", "hand": PON, "offered": "C", "seat": 2, "available": ["pon"]}


@pytest.fixture
def client(monkeypatch):
    def no_session(*args, **kw):
        pytest.fail("Attempted to create a game for a single observation")

    monkeypatch.setattr(server, "Session", no_session)
    with TestClient(server.create_app(), base_url="http://127.0.0.1") as http:
        yield http


@pytest.fixture
def ranker(monkeypatch):
    """Preserve the production mask and rules, specify only the policy's preferences."""
    records = []
    preferred = []

    def rank(policy, hand, table, indices, **kwargs):
        records.append((list(hand), table.model_copy(deep=True), indices.copy(), kwargs))
        action = preferred.pop(0) if preferred else -1
        order = sorted(indices, key=lambda i: i != action)
        return [(code, -float(index)) for index, code in enumerate(order)]

    monkeypatch.setattr(live_mortal, "_policy", lambda: object())
    monkeypatch.setattr(snapshot, "rank_snapshot", rank)
    return records, preferred


def test_preflight_needs_no_image_or_session_and_cannot_cross_origins(client, ranker):
    response = client.get(API)
    assert response.json()["available"]
    assert response.headers["Cache-Control"] == "no-store"
    assert client.get("/live-engine.js").is_success
    blocked = client.post(
        API, json={"kind": "discard", "hand": HAND}, headers={"Origin": "https://other.test"}
    )
    assert blocked.status_code == 403
    assert not ranker[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "other"},
        {"hand": ["5mr"] * 14},
        {"drawn": "C"},
        {"drawn": "P", "previous": HAND[:-1]},
        {"opponents": [["C"]]},
        {"available": ["kan"]},
        {"context": {"hidden_wall": ["F"]}},
        {"context": {"scores": [25000] * 3}},
        {"context": {"scores": [20000, 30000, 29901, 20099]}},
        {"context": {"remaining": -1}},
        {"context": {"remaining": 71}},
        {"context": {"kyoku": 0}},
        {"context": {"kyoku": True}},
        {"context": {"river_slots": [[1], [], [], []]}},
        {"context": {"rivers": [["2s", "2s"], [], [], []], "river_slots": [[2, 2], [], [], []]}},
        {"context": {"rivers": [["2s"], [], [], []], "river_slots": [[18], [], [], []]}},
        {"context": {"rivers": [[*["E"] * 4], [], [], []]}},
    ],
)
def test_invalid_evidence_never_enters_model(client, ranker, changes):
    assert client.post(API, json={"kind": "discard", "hand": HAND, **changes}).status_code == 422
    assert not ranker[0]


@pytest.mark.parametrize(
    "body",
    [
        {"kind": "discard", "hand": HAND, "available": ["win"]},
        {"kind": "discard", "hand": HAND, "context": {"riichi": [True, False, False, False]}},
        {"kind": "discard", "hand": HAND[:11]},
        {"kind": "discard", "hand": HAND[:11], "context": {"melds": ["C"] * 4}},
        {"kind": "discard", "hand": HAND[:11], "previous": HAND[:12], "context": {"melds": ["C"] * 3}},
        {"kind": "discard", "hand": "1m 2m 3m 2p 3p 4p 5p 6p 7p 2s 3s 4s C C".split()},
        {**CALL, "available": ["win", "pon"]},
        {**CALL, "context": {"remaining": 0}},
        {**CALL, "available": ["chi"]},
        {**CALL, "offered": "3m"},
    ],
)
def test_suppressed_or_ambiguous_actions_never_trigger_inference(client, ranker, body):
    response = client.post(API, json=body)
    assert response.is_success
    assert set(response.json()) == {"engine", "note", "ms"}
    assert response.json()["engine"] == "rules"
    assert not ranker[0]


@pytest.mark.parametrize("error", [ModelError("missing"), ValueError("bad weights"), OSError("bad dll")])
def test_failure_is_explicit_and_does_not_replace_rule_answers(client, monkeypatch, error):
    def missing():
        raise error

    monkeypatch.setattr(live_mortal, "_policy", missing)
    assert client.get(API).json()["available"] is False
    response = client.post(API, json={"kind": "discard", "hand": HAND}).json()
    assert response["engine"] == "rules" and "candidates" not in response
    assert str(error) not in response["note"]
    assert client.post("/api/live/hand", json={"hand": HAND}).json()["status"] == "ready"


@pytest.mark.parametrize("problem", ["empty", "nan", "invalid", "duplicate"])
def test_invalid_scores_never_replace_a_valid_rule(client, ranker, monkeypatch, problem):
    def corrupt(_policy, _hand, _table, indices, **kwargs):
        if problem == "empty":
            return []
        indices = list(indices)
        if problem == "invalid":
            indices[-1] = 45
        if problem == "duplicate":
            indices[-1] = indices[0]
        return [(i, float("nan") if problem == "nan" else 1.0) for i in indices]

    monkeypatch.setattr(snapshot, "rank_snapshot", corrupt)
    data = client.post(API, json={"kind": "discard", "hand": HAND}).json()
    assert data["engine"] == "rules" and "candidates" not in data


def test_all_distinct_faces_are_scored_and_genbutsu_still_wins(client, ranker):
    records, preferred = ranker
    preferred.append(27)
    data = client.post(API, json={"kind": "discard", "hand": HAND, "context": DEFENSE}).json()
    assert data["engine"] == "mortal"
    assert data["candidates"][0]["tile"] == "1m"
    assert data["candidates"][0]["safe_seats"] == [1]
    assert len(records[0][2]) == len(set(HAND)) > len(data["candidates"]) == 3
    assert 36 in records[0][2] and 22 not in records[0][2]
    mixed = [*HAND[:-1], "5s"]
    client.post(API, json={"kind": "discard", "hand": mixed, "drawn": "5s"})
    assert {22, 36} <= set(records[1][2])
    assert records[1][3]["drawn"] == "5s"


@pytest.mark.parametrize("context", [{}, {"remaining": 0}, {"rivers": [[], ["F"], [], []]}])
def test_a_single_extra_field_cannot_break_tenpai_without_evidence(client, ranker, context):
    ranker[1].append(27)
    data = client.post(API, json={"kind": "discard", "hand": TENPAI, "context": context}).json()
    assert data["candidates"][0]["shanten"] == 0
    assert 37 not in ranker[0][0][2]


def test_declaration_reranks_only_tenpai_discards_and_hold_is_distinct(client, ranker):
    records, preferred = ranker
    preferred.extend([37, 30, 30])
    req = {"kind": "discard", "hand": TENPAI, "drawn": "N", "available": ["riichi"]}
    reach = client.post(API, json=req).json()
    assert reach["decision"] == reach["riichi_advice"]["action"] == "riichi"
    assert reach["riichi_advice"]["discard"] == reach["candidates"][0]["tile"] == "N"
    assert all(c["shanten"] == 0 for c in reach["candidates"])
    assert len(records) == 2 and 37 in records[0][2]
    assert records[1][2] == [30] and records[1][3] == {"drawn": "N", "declared": True}
    hold = client.post(API, json=req).json()
    assert hold["riichi_advice"]["action"] == "hold" and hold["decision"] == "discard"
    assert len(records) == 3


@pytest.mark.parametrize(
    "context", [{"scores": [900, 30000, 34100, 35000]}, {"remaining": 3}, {"remaining": 0}]
)
def test_point_and_wall_guards_are_shared_by_rules_and_model(client, ranker, context):
    req = {"hand": TENPAI, "context": context}
    rule = client.post("/api/live/hand", json=req).json()
    assert rule["riichi_advice"]["action"] == "hold"
    for available in (["riichi"], []):
        res = client.post(API, json={"kind": "discard", **req, "available": available}).json()
        assert res["riichi_advice"]["action"] == "hold"
    assert all(37 not in codes for _, _, codes, _ in ranker[0])


def test_last_discard_never_produces_a_chi_or_pon_even_if_model_is_off(client):
    req = {k: v for k, v in CALL.items() if k != "kind"}
    req["context"] = {"remaining": 0}
    assert client.post("/api/live/call", json=req).json()["advice"]["action"] == "check"
    plan = client.post("/api/live/plan", json={"hand": PON, "context": req["context"]}).json()
    assert plan["status"] == "unavailable" and plan["options"] == []


def test_call_counts_highlighted_discard_once_and_preserves_slots_and_seat(client, ranker):
    records, preferred = ranker
    preferred.extend([45, 41])
    context = {"rivers": [[], [], ["S", "C"], []], "river_slots": [[], [], [2, 5], []]}
    body = {**CALL, "in_river": True, "context": context}
    original = deepcopy(body)
    decision = client.post(API, json=body).json()
    assert decision["decision"] == "pass" and decision["advice"]["seat"] == 2
    assert records[0][2] == [41, 45]
    observed = records[0][1]
    assert observed.rivers[2] == ["S"] and observed.river_slots[2] == [2, 5]
    assert records[0][3] == {"offered": "C", "seat": 2}
    pon = client.post(API, json=body).json()
    assert pon["advice"]["action"] == "pon" and pon["advice"]["discard"] == "9m"
    assert body == original
    assert client.post(API, json={**body, "offered": "F"}).status_code == 422


def test_called_group_is_prepended_and_the_same_followup_survives(client, ranker):
    records, preferred = ranker
    hand = "3s 4m 9m 8m 2p 6p 3p 2p C C".split()
    context = {
        "melds": ["E"] * 3,
        "seat_wind": "E",
        "rivers": [[], [], ["C"], []],
        "river_slots": [[], [], [5], []],
    }
    preferred.extend([41, 8, 8])  # 9m would lose shanten.
    advice = client.post(API, json={**CALL, "hand": hand, "in_river": True, "context": context}).json()[
        "advice"
    ]
    assert advice["action"] == "pon" and advice["shanten"] == 2
    assert len(records) == 2 and records[1][3]["after_call"]
    after = records[1][1]
    assert after.melds == ["C"] * 3 + ["E"] * 3
    assert after.rivers[2] == after.river_slots[2] == []
    follow = client.post(
        API, json={"kind": "discard", "hand": hand[:-2], "previous": hand, "context": after.model_dump()}
    ).json()
    assert follow["candidates"][0]["tile"] == advice["discard"] != "9m"
    assert records[1][2] == records[2][2]


def test_chi_must_preserve_the_confirmed_yaku_when_only_one_discard_remains(client, ranker):
    ranker[1].append(39)
    req = {
        "kind": "call",
        "hand": CHI,
        "offered": "5s",
        "seat": 3,
        "available": ["chi"],
        "context": {**BOARD, "rivers": [[], [], [], ["5s"]]},
        "in_river": True,
    }
    advice = client.post(API, json=req).json()["advice"]
    assert advice["consumed"] == ["4s", "6s"] and advice["discard"] == "9s"
    hand = CHI.copy()
    for tile in advice["consumed"]:
        hand.remove(tile)
    follow = {"hand": hand, "previous": CHI, "context": {**BOARD, "melds": ["4s", "6s", "5s"]}}
    rule = client.post("/api/live/hand", json=follow).json()
    assert [c["tile"] for c in rule["candidates"]] == ["9s"]
    decision = client.post(API, json={"kind": "discard", **follow}).json()
    assert decision["engine"] == "rules" and len(ranker[0]) == 1


def test_visible_open_yaku_survives_a_model_that_prefers_no_yaku(client, ranker):
    hand = "2m 3m 4m 2p 2p 3p 4p 5p 6s 8s 9s".split()
    ctx = {"melds": ["4s", "5s", "6s"], "indicators": ["8s"]}
    ranker[1].append(23)
    req = {"kind": "discard", "hand": hand, "drawn": "9s", "context": ctx}
    selected = client.post(API, json=req).json()["candidates"][0]
    assert selected["tile"] == "9s" and selected["ron_priority"] == 2


@pytest.mark.model
def test_real_weights_dispatch_discard_chi_pon_pass_and_riichi(client):
    if not (model_dir() / POLICY.filename).is_file():
        pytest.skip("Requires verified optional weights")
    assert client.get(API).json()["available"]
    rule = client.post("/api/live/hand", json={"hand": HAND}).json()
    assert rule["candidates"][0]["tile"] == "E"
    data = client.post(API, json={"kind": "discard", "hand": HAND}).json()
    assert data["engine"] == "mortal" and data["candidates"][0]["tile"] == "P"
    assert data["ms"] > 0 and "q" not in data and "hand" not in data
    decision = live_mortal.decide
    entry = ModelCall(**CALL, context={**BOARD, "remaining": 20})
    assert decision(entry)["decision"] == "pon"
    assert decision(ModelCall(**CALL))["decision"] == "pass"
    entry = ModelCall(kind="call", hand=CHI, seat=3, offered="5s", available=["chi"], context=BOARD)
    assert decision(entry)["decision"] == "chi"
    reach = ModelDiscard(kind="discard", hand=TENPAI, drawn="N", context=BOARD, available=["riichi"])
    assert decision(reach)["decision"] == "riichi"

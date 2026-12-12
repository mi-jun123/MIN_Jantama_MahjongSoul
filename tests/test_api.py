from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from quehun import server
from quehun.ranking import GOLD_SOUTH


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server.secrets, "randbits", lambda _: 42)
    with TestClient(server.create_app(), base_url="http://127.0.0.1") as c:
        yield c


def new_game(client, **kwargs):
    resp = client.post("/api/games", json={"engine": "rules", **kwargs})
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    return resp.json()


@pytest.mark.parametrize(
    ("path", "mime"),
    [
        ("/", "text/html"),
        ("/table.js", "text/javascript"),
        ("/tiles.js", "text/javascript"),
        ("/table.css", "text/css"),
        ("/crane.svg", "image/svg+xml"),
    ],
)
def test_browser_file_types(client, path, mime):
    resp = client.get(path)
    assert resp.is_success
    assert resp.headers["content-type"].split(";")[0] == mime


def test_double_click_applies_once(client):
    initial = new_game(client)
    url = "/api/games/" + initial["id"]
    data = {"version": initial["version"], "index": initial["advice"]["index"]}
    barrier = Barrier(2)

    def play():
        barrier.wait(timeout=3)
        return client.post(url + "/play", json=data)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = [pool.submit(play) for _ in range(2)]
        results = [f.result(timeout=5) for f in responses]
    assert sorted(r.status_code for r in results) == [200, 409]
    current = client.get(url).json()
    assert current == next(r.json() for r in results if r.status_code == 200)
    assert current["version"] == 1


def test_failed_response_rolls_back_before_retry(monkeypatch):
    monkeypatch.setattr(server.secrets, "randbits", lambda _: 42)
    config = server.NewGame(engine="rules")
    original = server.Session(config)
    retry = server.Session(config)
    move = server.Play(version=0, index=3)
    with monkeypatch.context() as m:

        def interrupt(_):
            raise RuntimeError("模拟生成新局面时异常")

        m.setattr(retry, "snapshot", interrupt)
        with pytest.raises(RuntimeError):
            retry.advance(move)
    assert retry.state["version"] == 0
    assert retry.game.view() == original.game.view()
    original.advance(move)
    retry.advance(move)
    assert retry.game.view() == original.game.view()


def test_random_seat_is_selected_once(client, monkeypatch):
    monkeypatch.setattr(server.secrets, "randbelow", lambda n: n - 1)
    state = new_game(client, seat=-1)
    assert state["seat"] == -1 and state["players"][0]["start_seat"] == 3


def test_invalid_actions_do_not_advance_or_mutate_other_table(client):
    first, second = new_game(client), new_game(client)
    assert first["id"] != second["id"]
    url = "/api/games/" + first["id"]
    for i in (True, -1, len(first["actions"]), 0.5, "1", None):
        assert client.post(url + "/play", json={"version": 0, "index": i}).status_code == 422
    assert client.post(url + "/next", json={"version": 0}).status_code == 422
    assert client.get(url).json() == first
    assert client.post(url + "/play", json={"version": 0, "index": 0}).is_success
    assert client.get("/api/games/" + second["id"]).json() == second
    assert client.get("/api/games/not-existing").status_code == 404


def test_input_boundary(client):
    for payload in (
        {"stars": 4},
        {"engine": "remote"},
        {"seed": 123},
        {"stars": True},
        {"seat": 4},
        {"seat": -2},
        {"rank": "unknown"},
    ):
        assert client.post("/api/games", json=payload).status_code == 422
    assert (
        client.post("/api/games", json={}, headers={"Origin": "https://external.example"}).status_code
        == 403
    )
    assert client.get("/", headers={"Host": "external.example"}).status_code == 400
    assert client.post(
        "/api/games", json={"engine": "rules"}, headers={"Origin": "http://127.0.0.1"}
    ).is_success


def test_missing_weights_fall_back_without_internal_paths(client, monkeypatch):
    def fail():
        raise FileNotFoundError("/local/private/directory/model")

    monkeypatch.setattr("quehun.coach.load_model", fail)
    state = new_game(client, engine="auto")
    assert state["engine"] == "规则策略"
    assert "模型" in state["notice"] and "private" not in state["notice"]
    assert state["advice"]["tenpai"] is None


def test_multiple_warnings_survive_until_next_turn(client, monkeypatch):
    class Faulty:
        broken = True

        def rank(self, obs):
            if self.broken and obs.player_id != 2:
                raise ValueError("opponent failed")
            return [(i, -i) for i in range(len(obs.legal_actions()))]

        def tenpai(self, obs):
            if self.broken:
                raise ValueError("no tenpai")

    policy = Faulty()
    monkeypatch.setattr("quehun.coach.load_model", lambda: policy)
    state = new_game(client, seat=2, engine="auto")
    assert "规则策略" in state["notice"] and "听牌" in state["notice"]
    assert state["advice"]["source"] == "Mortal v3"
    policy.broken = False
    following = client.post(
        f"/api/games/{state['id']}/play", json={"version": 0, "index": state["advice"]["index"]}
    )
    assert following.json()["notice"] is None


@pytest.mark.parametrize(("seat", "rank"), [(0, "雀杰"), (2, "雀豪")])
def test_full_hanchan_through_api(client, seat, rank):
    state = new_game(client, stars=3, rank=rank, seat=seat)
    url = "/api/games/" + state["id"]
    assert state["phase"] == "playing"
    assert state["dealer"] == (-seat) % 4
    rounds = 0
    start_scores = [25000] * 4
    for version in range(1500):
        assert state["version"] == version
        assert not {"seed", "hands", "wall", "events", "tehais"}.intersection(state)
        assert all("hand" not in p for p in state["players"])
        assert state["players"][state["dealer"]]["wind"] == "东"
        assert [p["start_seat"] for p in state["players"]] == [(seat + i) % 4 for i in range(4)]
        if last := state["last_discard"]:
            assert last["seat"] != 0
            assert state["players"][last["seat"]]["river"][-1]["tile"] == last["tile"]
        scores = [p["score"] for p in state["players"]]
        assert sum(scores) + 1000 * state["kyotaku"] == 100000
        if state["phase"] != "playing":
            assert state["result"]["deltas"] == [s - start_scores[i] for i, s in enumerate(scores)]
            start_scores = scores
        if state["phase"] == "game_end":
            assert rounds >= 1
            assert state["pt"] == GOLD_SOUTH[rank, 3].points(scores[-seat:] + scores[:-seat], seat)
            assert state["advice"] is None and not state["actions"]
            assert client.post(url + "/next", json={"version": version}).status_code == 422
            return
        assert state["pt"] is None
        data = {"version": version}
        if state["phase"] == "playing":
            advice = state["advice"]
            assert 1 <= len(advice["candidates"]) <= 3
            assert advice["index"] == advice["candidates"][0]["index"]
            for candidate in advice["candidates"]:
                index = candidate["index"]
                assert state["actions"][index]["index"] == index
            data["index"] = advice["index"]
            endpoint = "/play"
        else:
            assert state["phase"] == "round_end" and state["result"]
            assert state["advice"] is None and not state["actions"]
            rounds += 1
            endpoint = "/next"
        response = client.post(url + endpoint, json=data)
        response.raise_for_status()
        state = response.json()
    pytest.fail("半庄未能结束")

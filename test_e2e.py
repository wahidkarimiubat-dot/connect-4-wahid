"""End-to-end API tests against an in-process server with a temp DB."""
import http.cookiejar
import json
import threading
import urllib.error
import urllib.request

import pytest

import server as server_mod
from learner import OnlineLearner
from store import Database, SessionPool


class Client:
    def __init__(self, base):
        self.base = base
        self.csrf = ""
        self.last_headers = {}
        jar = http.cookiejar.CookieJar()
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    def call(self, path, body=None, code=200, send_csrf=True):
        data = json.dumps(body).encode() if body is not None else None
        headers = {}
        if data:
            headers["Content-Type"] = "application/json"
        if send_csrf:
            token = self.csrf if send_csrf is True else send_csrf
            if token:
                headers["X-CSRF-Token"] = token
        req = urllib.request.Request(
            self.base + path, data=data,
            method="POST" if body is not None else "GET",
            headers=headers)
        try:
            r = self.op.open(req)
            got, payload = r.status, json.loads(r.read())
            self.last_headers = r.headers
        except urllib.error.HTTPError as e:
            got, payload = e.code, json.loads(e.read())
            self.last_headers = e.headers
        assert got == code, f"{path}: got {got} expected {code}: {payload}"
        if isinstance(payload, dict) and isinstance(payload.get("csrf"), str):
            self.csrf = payload["csrf"]
        return payload


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c4")
    old = (server_mod.sessions, getattr(server_mod, "db", None), server_mod.learner)
    server_mod.sessions = SessionPool()
    server_mod.db = Database(sqlite_path=str(tmp / "e2e.db"))
    server_mod.learner = OnlineLearner(enabled=True)  # no background thread
    srv = server_mod.ThreadingHTTPServer(("127.0.0.1", 0), server_mod.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()
    srv.server_close()
    server_mod.sessions, server_mod.db, server_mod.learner = old


def test_auth_flow(base):
    c = Client(base)
    r = c.call("/api/register", {"username": "tester", "password": "pass1234"})
    assert r["user"] == "tester"
    c.call("/api/register", {"username": "tester", "password": "pass1234"}, 409)
    Client(base).call("/api/register", {"username": "someone", "password": "short"}, 400)
    c3 = Client(base)
    c3.call("/api/login", {"username": "tester", "password": "WRONG"}, 401)
    r = c3.call("/api/login", {"username": "tester", "password": "pass1234"})
    assert r["user"] == "tester"
    me = c3.call("/api/me")
    assert me["signed_in"] and me["user"] == "tester"
    out = c3.call("/api/logout", {})
    assert out["user"] is None
    assert not c3.call("/api/me")["signed_in"]


def test_reset_creates_usable_session_and_keeps_user(base):
    c = Client(base)
    c.call("/api/register", {"username": "resetuser", "password": "pass1234"})
    st = c.call("/api/reset", {"first": "player", "difficulty": "easy", "name": "resetuser"})
    assert st["user"] == "resetuser" and st["name"] == "resetuser"
    st = c.call("/api/move", {"col": 3})
    assert st["ai_turn"]
    st = c.call("/api/ai_move", {})
    assert st["your_turn"]
    assert len(st["board"]["history"]) == 2
    # AI-first new game (MCTS runs during reset) still yields a playable game
    st = c.call("/api/reset", {"first": "ai", "difficulty": "easy"})
    assert st["your_turn"] and len(st["board"]["history"]) == 1
    st = c.call("/api/move", {"col": st["board"]["legal_moves"][0]})
    assert st["ai_turn"] or st["outcome"] is not None
    st = c.call("/api/ai_move", {})
    assert st["your_turn"] or st["outcome"] is not None


def test_undo_rejected_while_ai_pending_and_works_after_reply(base):
    c = Client(base)
    c.call("/api/register", {"username": "undouser", "password": "pass1234"})
    c.call("/api/reset", {"first": "player", "difficulty": "easy", "name": "undouser"})
    c.call("/api/move", {"col": 3})
    c.call("/api/undo", {}, 409)       # AI reply pending
    c.call("/api/ai_move", {})
    st = c.call("/api/undo", {})
    assert st["board"]["history"] == []


def test_full_game_records_account_and_feeds_learner(base):
    c = Client(base)
    c.call("/api/register", {"username": "playuser", "password": "pass1234"})
    st = c.call("/api/reset", {"first": "player", "difficulty": "easy", "name": "playuser"})
    while st["outcome"] is None:
        if st["your_turn"]:
            col = st["board"]["legal_moves"][-1]
            st = c.call("/api/move", {"col": col})
        else:
            st = c.call("/api/ai_move", {})
    names = [r["user_id"] for r in c.call("/api/leaderboard")["leaderboard"]]
    assert "playuser" in names
    assert len(c.call("/api/history")["games"]) >= 1
    about = c.call("/api/about")
    assert about["learner"]["new_games"] >= 1 or about["learner"]["buffer"] >= 1
    # undo after game over is rejected and cannot double-count the result
    c.call("/api/undo", {}, 409)


def test_guest_games_never_enter_leaderboard(base):
    c = Client(base)
    st = c.call("/api/state")
    assert st["name"] == "anonymous" and st["user"] is None
    c.call("/api/reset", {"first": "player", "difficulty": "easy", "name": "playuser"})
    st = c.call("/api/move", {"col": 3})
    st = c.call("/api/ai_move", {})
    assert st["name"] == "playuser" and st["user"] is None
    lb = [r["user_id"] for r in c.call("/api/leaderboard")["leaderboard"]]
    assert "playuser" in lb            # only the real account row exists
    assert len(lb) == len(set(lb))


def test_bad_requests_and_session_isolation(base):
    c = Client(base)
    st = c.call("/api/move", {"col": 3}, 400)   # no session/game yet
    assert st["error"]
    c.call("/api/name", "not-an-object", 400)
    # two independent browsers do not share games
    c1, c2 = Client(base), Client(base)
    c1.call("/api/reset", {"first": "player", "difficulty": "easy", "name": "anon1"})
    c2.call("/api/state")
    s1 = c1.call("/api/move", {"col": 3})
    s2 = c2.call("/api/state")
    assert len(s1["board"]["history"]) == 1
    assert s2["board"]["history"] == []


def test_cookie_flags_and_csrf_enforcement(base):
    c = Client(base)
    c.call("/api/state")
    cookie = c.last_headers.get("Set-Cookie", "")
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie
    assert "SameSite=None" not in cookie
    c.call("/api/reset", {"first": "player", "difficulty": "easy"})
    assert c.csrf
    c.call("/api/move", {"col": 3}, 403, send_csrf=False)
    c.call("/api/move", {"col": 3}, 403, send_csrf="wrong")
    st = c.call("/api/move", {"col": 3})
    assert st["ai_turn"]


def test_malformed_types_do_not_crash(base):
    c = Client(base)
    st = c.call("/api/reset", {"first": [], "difficulty": [], "name": 123})
    assert st["difficulty"] == "medium" and st["name"] == "anonymous"
    st = c.call("/api/difficulty", {"level": []})
    assert st["difficulty"] == "medium"
    c.call("/api/register", {"username": 123, "password": "password123"}, 400)
    c.call("/api/reset", {"difficulty": []})


def test_anonymous_reads_do_not_create_sessions(base):
    before = len(server_mod.sessions._sessions)
    for path in ("/api/me", "/api/history"):
        with urllib.request.urlopen(base + path) as r:
            json.loads(r.read())
    assert len(server_mod.sessions._sessions) == before


def test_anonymous_move_does_not_create_session(base):
    before = len(server_mod.sessions._sessions)
    c = Client(base)
    c.call("/api/move", {"col": 3}, 400)
    assert len(server_mod.sessions._sessions) == before

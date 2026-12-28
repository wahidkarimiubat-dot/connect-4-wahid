"""Persistence, auth, and session tests against an isolated temp SQLite DB."""
import hashlib
import sqlite3
import threading

import pytest

import store as store_mod
from store import (Database, GameSession, GUEST_PREFIX, PBKDF2_ITERATIONS,
                   SessionPool)


def make_db(tmp_path):
    return Database(sqlite_path=str(tmp_path / "test.db"))


def test_users_and_password_hashing(tmp_path):
    db = make_db(tmp_path)
    assert db.create_user("Alice", "correct-horse")
    assert not db.create_user("alice", "another-pass")
    assert db.verify_user("alice", "correct-horse")
    assert not db.verify_user("alice", "wrong")
    assert not db.create_user("bob", "short")
    stored = db._fetch_stored_hash("alice")
    assert stored.startswith(f"pbkdf2_sha256${PBKDF2_ITERATIONS}$")


def test_legacy_password_hash_still_verifies(tmp_path):
    db = make_db(tmp_path)
    salt = b"0123456789abcdef"
    dk = hashlib.pbkdf2_hmac("sha256", b"oldpass", salt, 10_000, dklen=32)
    assert db._verify_password("oldpass", f"{salt.hex()}:{dk.hex()}")


def test_sqlite_user_creation_is_committed(tmp_path):
    db = make_db(tmp_path)
    assert db.create_user("alice", "correct-horse")
    con = sqlite3.connect(str(tmp_path / "test.db"))
    assert con.execute("SELECT COUNT(*) FROM users WHERE user_id = 'alice'").fetchone()[0] == 1
    con.close()


def test_db_reconnect_does_not_deadlock(tmp_path):
    db = make_db(tmp_path)
    db.conn.close()
    done = threading.Event()
    result = {}

    def run():
        result["score"] = db.user_score("alice")
        done.set()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert done.wait(5.0)
    t.join(timeout=1.0)
    assert result["score"] is None
    assert db._broken is False


def test_leaderboard_excludes_guests_and_guest_keys_do_not_collide(tmp_path):
    db = make_db(tmp_path)
    db.record_game("alice", "you", "easy", [3, 3], 100)
    db.record_game(GUEST_PREFIX + "alice", "you", "easy", [3, 3], 100)
    db.record_game(GUEST_PREFIX + "anonymous", "ai", "easy", [3, 3], 100)
    assert [r["user_id"] for r in db.leaderboard(10)] == ["alice"]
    assert db.recent_games("alice")[0]["result"] == "you"
    assert db.recent_games(GUEST_PREFIX + "alice")[0]["result"] == "you"
    assert db.recent_games(GUEST_PREFIX + "anonymous")[0]["result"] == "ai"


def test_undo_rules():
    s = GameSession(first="player", difficulty="easy", name="eve")
    s.player_move(3)
    assert s.ai_pending
    with pytest.raises(store_mod.GameError):
        s.undo()                       # AI reply still pending
    s.ai_move()
    assert not s.ai_pending
    s.undo()                           # removes player move + AI reply
    assert s.board.history == []
    assert s.storage_key() == GUEST_PREFIX + "eve"


def test_game_over_blocks_undo(monkeypatch):
    def fake_mcts(net, board, num_simulations=0):
        legal = board.legal_moves()
        return (6 if 6 in legal else legal[0]), None, 0.0
    monkeypatch.setattr(store_mod, "run_mcts", fake_mcts)
    s = GameSession(first="player", difficulty="easy", name="eve")
    for _ in range(4):
        s.player_move(0)
        if s.outcome() is None:
            s.ai_move()
    assert s.outcome() == "you"
    with pytest.raises(store_mod.GameError):
        s.undo()


def test_invalid_difficulty_falls_back_to_medium():
    s = GameSession(first="player", difficulty="nonsense")
    assert s.difficulty == "medium"
    assert s.game_difficulty == "medium"


def test_session_pool_add_get_rotate_remove():
    pool = SessionPool(max_sessions=2)
    s1 = GameSession(first="player", difficulty="easy")
    s2 = GameSession(first="player", difficulty="easy")
    s3 = GameSession(first="player", difficulty="easy")
    pool.add("t1", s1)
    pool.add("t2", s2)
    assert pool.get("t1") is s1
    t_new = pool.rotate("t1")
    assert t_new != "t1" and pool.get("t1") is None and pool.get(t_new) is s1
    pool.remove(t_new)
    assert pool.get(t_new) is None
    pool.add("t3", s3)
    pool.add("t4", GameSession(first="player", difficulty="easy"))
    # max_sessions=2 -> at most 2 live sessions
    assert len(pool._sessions) <= 2


def test_ai_first_construction_happens_outside_pool_lock(monkeypatch):
    slowed = threading.Event()

    def fake_mcts(net, board, num_simulations=0):
        slowed.set()
        return board.legal_moves()[0], None, 0.0
    monkeypatch.setattr(store_mod, "run_mcts", fake_mcts)
    pool = SessionPool()
    result = {}

    def build():
        result["s"], result["tok"], result["new"] = pool.get_or_create(
            None, {"first": "ai", "difficulty": "easy"})
    th = threading.Thread(target=build)
    th.start()
    assert slowed.wait(5)
    # The pool lock must be acquirable while the AI-first MCTS is running.
    assert pool.lock.acquire(timeout=1)
    pool.lock.release()
    th.join(timeout=5)
    assert not th.is_alive()
    assert result["new"] is True and result["tok"]

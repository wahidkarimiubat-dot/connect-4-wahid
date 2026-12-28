"""Multi-user game sessions, user accounts, and persistence.

Game sessions are in-memory (keyed by an opaque token in a cookie or the
`session` query param), so any number of browsers can play at once.  Each
session carries its own re-entrant lock so concurrent requests for the same
player (double clicks, retries, two tabs) cannot corrupt the game.

User accounts (username + password) live in the database when one is
available; passwords are PBKDF2-HMAC-SHA256 hashed with a per-user salt
(600k iterations; legacy 10k hashes still verify). Without a database,
accounts fall back to an in-memory store (lost on restart).

Persistence is pluggable:
  * Postgres (Neon)  — used when DATABASE_URL is set (production / Render)
  * SQLite file     — local development, zero dependencies
    (path override: C4_DB_PATH env var, or Database(sqlite_path=...))

Signed-in accounts are recorded under their username; guests are recorded
under a "guest:<name>" key that is never shown on the leaderboard and never
collides with an account name.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid

from connect4.game import Board, GameError, P1, P2
from connect4.mcts import run_mcts
from model import get_net

ROOT = os.path.dirname(os.path.abspath(__file__))

DEPTHS = {"easy": 40, "medium": 160, "hard": 600}
MIN_PASSWORD = 8
PBKDF2_ITERATIONS = 600_000
LEGACY_ITERATIONS = 10_000
GUEST_PREFIX = "guest:"


# ---------------------------------------------------------------- session

class GameSession:
    """One player's active game against the AI (thread-safe via RLock)."""

    def __init__(self, first: str = "player", difficulty: str = "medium", name: str = ""):
        self.lock = threading.RLock()
        self.board = Board()
        self.ai_first = first == "ai"
        self.difficulty = difficulty if isinstance(difficulty, str) and difficulty in DEPTHS else "medium"
        # The difficulty the game started at; recorded with the game so a
        # mid-game switch doesn't relabel the whole game.
        self.game_difficulty = self.difficulty
        raw_name = name if isinstance(name, str) else ""
        self.name = raw_name.strip()[:32] or "anonymous"
        self.csrf_token = secrets.token_hex(16)
        self.started = time.time()
        self.undo_stack: list[int] = []
        self.recorded = False
        self.user: str | None = None      # signed-in account (None = guest)
        self.ai_last_ms = 0.0
        self.last_active = time.time()
        self.ai_pending = False           # player moved, AI reply not yet played
        if self.ai_first:
            self._ai_plays()

    # -- convenience ------------------------------------------------------
    def you(self) -> int:
        return P2 if self.ai_first else P1

    def ai(self) -> int:
        return P1 if self.ai_first else P2

    def storage_key(self) -> str:
        """Key used in the DB: the account name, or a guest-namespaced name."""
        return self.user if self.user else GUEST_PREFIX + self.name

    def rotate_csrf(self) -> str:
        with self.lock:
            self.csrf_token = secrets.token_hex(16)
            return self.csrf_token

    def outcome(self) -> str | None:
        """'you' | 'ai' | 'draw' once the game is over, else None."""
        with self.lock:
            w = self.board.winner
            if w is not None:
                return "you" if w == self.you() else "ai"
            if not self.board.legal_moves():
                return "draw"
            return None

    # -- play -------------------------------------------------------------
    def player_move(self, col: int) -> None:
        """Drop the player's piece. The AI does not move until ai_move()."""
        with self.lock:
            if self.board.done or self.outcome() is not None:
                raise GameError("game is over")
            if self.board.to_move != self.you():
                raise GameError("not your turn")
            self.board.make_move(col)
            self.undo_stack.append(col)
            self.ai_pending = self.outcome() is None
            self.last_active = time.time()

    def ai_move(self) -> None:
        """Play the AI's reply to the player's last move (if any)."""
        with self.lock:
            if self.board.done or self.outcome() is not None:
                return
            if not self.ai_pending:
                raise GameError("AI is not waiting")
            self._ai_plays()
            self.ai_pending = False
            self.last_active = time.time()

    def undo(self) -> None:
        """Undo the player's last move and the AI's reply (2 plies)."""
        with self.lock:
            if self.ai_pending:
                raise GameError("wait for the AI's reply before undoing")
            if self.outcome() is not None:
                raise GameError("game is over")
            if len(self.board.history) < 2:
                raise GameError("nothing to undo")
            for _ in range(2):
                self.board.undo()
                if self.undo_stack:
                    self.undo_stack.pop()
            self.last_active = time.time()

    # -- ai ----------------------------------------------------------------
    def _ai_plays(self):
        if self.board.done or self.outcome() is not None:
            return
        t0 = time.perf_counter()
        col, _, _ = run_mcts(get_net(), self.board,
                            num_simulations=DEPTHS[self.difficulty])
        self.board.make_move(col)
        self.ai_last_ms = (time.perf_counter() - t0) * 1000

    def state(self) -> dict:
        with self.lock:
            b = self.board
            out = self.outcome()
            return {
                "board": b.to_json(),
                "you": self.you(),
                "ai": self.ai(),
                "your_turn": (b.to_move == self.you()) and out is None,
                "ai_turn": out is None and b.to_move != self.you(),
                "outcome": out,
                "winning_line": b.winning_line(),
                "history": list(b.history),
                "difficulty": self.difficulty,
                "ai_last_ms": self.ai_last_ms,
                "name": self.name,
                "user": self.user,
                "csrf": self.csrf_token,
            }


# ---------------------------------------------------------------- sessions

class SessionPool:
    """In-memory session store with LRU-ish eviction (bounded).

    GameSession objects are constructed OUTSIDE the pool lock: an AI-first
    game runs MCTS in its constructor and must not stall every other user.
    """

    def __init__(self, max_sessions: int = 400):
        self._sessions: dict[str, GameSession] = {}
        self._order: list[str] = []
        self.max = max_sessions
        self.lock = threading.Lock()

    def get(self, token: str | None) -> GameSession | None:
        if not token:
            return None
        with self.lock:
            return self._sessions.get(token)

    def add(self, token: str, session: GameSession) -> None:
        with self.lock:
            self._sessions[token] = session
            if token in self._order:
                self._order.remove(token)
            self._order.append(token)
            while len(self._sessions) > self.max:
                old = self._order.pop(0)
                self._sessions.pop(old, None)

    def remove(self, token: str | None) -> None:
        if not token:
            return
        with self.lock:
            if token in self._sessions:
                self._sessions.pop(token, None)
                if token in self._order:
                    self._order.remove(token)

    def rotate(self, token: str | None) -> str | None:
        """Re-key an existing session under a fresh token (login/logout)."""
        if not token:
            return token
        with self.lock:
            if token not in self._sessions:
                return token
            new_token = secrets.token_hex(16)
            s = self._sessions.pop(token)
            self._order.remove(token)
            self._sessions[new_token] = s
            self._order.append(new_token)
            return new_token

    def get_or_create(self, token: str | None,
                      defaults: dict | None = None) -> tuple[GameSession, str, bool]:
        """Returns (session, token, created_new)."""
        if token:
            with self.lock:
                if token in self._sessions:
                    self._touch(token)
                    return self._sessions[token], token, False
        s = GameSession(**(defaults or {}))   # runs MCTS outside the lock
        new_token = uuid.uuid4().hex
        self.add(new_token, s)
        return s, new_token, True

    def touch(self, token: str):
        with self.lock:
            if token in self._sessions:
                self._touch(token)

    def _touch(self, token: str):
        if token in self._order:
            self._order.remove(token)
        self._order.append(token)


# ----------------------------------------------------------------- database

class Database:
    """SQLite (local) or Postgres/Neon (DATABASE_URL) persistence.

    If the database is unreachable the game still works; persistence just
    silently no-ops (and logs once) so a DB outage can't break playability.
    """

    def __init__(self, url: str | None = None, sqlite_path: str | None = None):
        self.kind = "none"
        self.conn = None
        self._url = url
        self._sqlite_path = (sqlite_path
                             or os.environ.get("C4_DB_PATH", "").strip()
                             or os.path.join(ROOT, "c4.db"))
        self._lock = threading.RLock()
        self._broken = False
        self._mem_users: dict[str, str] = {}   # user_id -> "salt:hash" (no-DB fallback)
        self._mem_user_failures = 0
        if url:
            # Try Postgres first, then fall back to SQLite.
            pg_ok = self._connect_pg_retry(url)
            if not pg_ok:
                print("[db] falling back to SQLite after PG connect failed")
                url = None  # force sqlite path below
        if not url:
            self.kind = "sqlite"
            self._connect_sqlite()
        else:
            # pg succeeded
            self.kind = "postgres"

    # -- setup ------------------------------------------------------------
    def _connect_pg_retry(self, url: str, retries: int = 3, delay: float = 1.0):
        """Attempt to connect to Postgres with a simple retry loop."""
        try:
            import psycopg  # noqa: F401
        except Exception as e:
            print(f"[db:postgres] driver unavailable: {e}")
            return False

        for i in range(retries):
            try:
                self._connect_pg(url)
                return True
            except Exception as e:
                if i == retries - 1:
                    print(f"[db:postgres] connection failed after {retries} attempts: {e}")
                    return False
                print(f"[db:postgres] attempt {i + 1} failed, retrying: {e}")
                time.sleep(delay)
        return False

    def _connect_pg(self, url: str):
        import psycopg

        kwargs = {"prepare_threshold": None} if "neon.tech" in url else {}
        self.conn = psycopg.connect(url, **kwargs, autocommit=True)
        self._url = url
        self._init_schema_pg()

    def _connect_sqlite(self):
        self.conn = sqlite3.connect(self._sqlite_path, check_same_thread=False)
        self._init_schema_sqlite()

    # -- (re)connect / keep alive ---------------------------------------
    def _reconnect_pg(self) -> bool:
        """Re-establish the Postgres connection (Neon drops idle ones)."""
        try:
            if self.conn is not None:
                try:
                    self.conn.close()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            url = self._url
            if not url:
                return False
            self._connect_pg(url)
            print("[db:postgres] reconnected")
            return True
        except Exception as e:
            print(f"[db:postgres] reconnect failed: {e}")
            return False

    def _reconnect_sqlite(self) -> bool:
        try:
            if self.conn is not None:
                try:
                    self.conn.close()
                except Exception:
                    pass
            self._connect_sqlite()
            print("[db:sqlite] reconnected")
            return True
        except Exception as e:
            print(f"[db:sqlite] reconnect failed: {e}")
            return False

    # -- (re)init schema ---------------------------------------------------
    def _init_schema_sqlite(self):
        with self._lock:
            c = self.conn
            c.executescript("""
            CREATE TABLE IF NOT EXISTS games (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id TEXT NOT NULL,
              result TEXT NOT NULL,
              difficulty TEXT NOT NULL,
              moves TEXT NOT NULL,
              duration_ms INTEGER NOT NULL,
              created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_games_user ON games(user_id, id DESC);
            CREATE TABLE IF NOT EXISTS scores (
              user_id TEXT PRIMARY KEY,
              wins INTEGER NOT NULL DEFAULT 0,
              losses INTEGER NOT NULL DEFAULT 0,
              draws INTEGER NOT NULL DEFAULT 0,
              updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS users (
              user_id TEXT PRIMARY KEY,
              password_hash TEXT NOT NULL,
              created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """)
            c.commit()

    def _init_schema_pg(self):
        with self._lock:
            c = self.conn
            c.execute("""
            CREATE TABLE IF NOT EXISTS games (
              id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
              user_id TEXT NOT NULL,
              result TEXT NOT NULL,
              difficulty TEXT NOT NULL,
              moves TEXT NOT NULL,
              duration_ms INTEGER NOT NULL,
              created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE TABLE IF NOT EXISTS scores (
              user_id TEXT PRIMARY KEY,
              wins INTEGER NOT NULL DEFAULT 0,
              losses INTEGER NOT NULL DEFAULT 0,
              draws INTEGER NOT NULL DEFAULT 0,
              updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE TABLE IF NOT EXISTS users (
              user_id TEXT PRIMARY KEY,
              password_hash TEXT NOT NULL,
              created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            """)
            try:
                c.execute("CREATE INDEX IF NOT EXISTS idx_games_user ON games(user_id, id DESC)")
            except Exception:
                pass

    # -- safe wrapper -----------------------------------------------------
    def _safe(self, fn):
        """Run a DB operation, auto-reconnecting once on failure."""
        if self.conn is None or self._broken:
            return
        with self._lock:
            try:
                fn()
            except Exception as e:
                if self._broken:
                    return
                print(f"[db:{self.kind}] error, attempting reconnect: {e}")
                ok = self._reconnect_pg() if self.kind == "postgres" else self._reconnect_sqlite()
                if not ok:
                    print(f"[db:{self.kind}] disabled after error: {e}")
                    self._broken = True
                    return
                try:
                    fn()
                except Exception as e2:
                    print(f"[db:{self.kind}] disabled after error: {e2}")
                    self._broken = True

    # -- user accounts ----------------------------------------------------
    @staticmethod
    def _sanitize_username(name: str) -> str:
        """Lowercase, strip, and restrict to [a-z0-9._-] up to 32 chars."""
        if not isinstance(name, str):
            return ""
        s = re.sub(r"[^a-z0-9._-]", "", name.lower()).strip(".")
        return s[:32]

    def _hash_password(self, password: str, salt: bytes) -> str:
        """Return a PBKDF2 hash string: pbkdf2_sha256$iters$salt_hex$hash_hex."""
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS, dklen=32
        )
        return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"

    def _verify_password(self, password: str, stored: str) -> bool:
        """Check a password against a stored hash (new or legacy format)."""
        try:
            parts = stored.split("$")
            if len(parts) == 4 and parts[0] == "pbkdf2_sha256":
                iters = int(parts[1])
                salt = bytes.fromhex(parts[2])
                expected = parts[3]
            else:  # legacy "salt_hex:hash_hex" at 10k iterations
                salt_hex, expected = stored.split(":", 1)
                salt = bytes.fromhex(salt_hex)
                iters = LEGACY_ITERATIONS
            dk = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, iters, dklen=32
            )
            return hmac.compare_digest(dk.hex(), expected)
        except Exception:
            return False

    def create_user(self, user_id: str, password: str) -> bool:
        """Create a new user. Returns True if created, False if user exists
        or the input is invalid. Falls back to an in-memory store when the
        database is unavailable, so login still works (lost on restart)."""
        user_id = self._sanitize_username(user_id)
        if (not user_id or not isinstance(password, str) or not password
                or len(password) < MIN_PASSWORD or len(user_id) > 32):
            return False

        # Hash outside the DB lock (600k PBKDF2 iterations are not instant).
        pw_hash = self._hash_password(password, secrets.token_bytes(16))

        # If the DB is broken, use the in-memory fallback.
        if self.conn is None or self._broken:
            with self._lock:
                if user_id in self._mem_users:
                    return False
                self._mem_users[user_id] = pw_hash
            print("[db] create_user in-memory fallback (no live DB)")
            return True

        inserted = False

        def fn():
            nonlocal inserted
            if self.kind == "postgres":
                cur = self.conn.execute(
                    "INSERT INTO users (user_id, password_hash) VALUES (%s, %s) "
                    "ON CONFLICT (user_id) DO NOTHING",
                    (user_id, pw_hash),
                )
            else:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO users (user_id, password_hash) VALUES (?, ?)",
                    (user_id, pw_hash),
                )
                inserted = getattr(cur, "rowcount", -1) == 1
                self.conn.commit()

        self._safe(fn)
        return inserted

    def verify_user(self, user_id: str, password: str) -> bool:
        """Verify a user's password. Returns True if correct."""
        user_id = self._sanitize_username(user_id)
        if not user_id or not isinstance(password, str):
            return False

        dummy_hash = (f"pbkdf2_sha256${PBKDF2_ITERATIONS}$"
                      f"{'00' * 16}${'00' * 32}")

        # In-memory fallback if the DB is down.
        if self.conn is None or self._broken:
            with self._lock:
                stored = self._mem_users.get(user_id)
            if stored is None:
                self._verify_password(password, dummy_hash)
                return False
            return self._verify_password(password, stored)

        stored = self._fetch_stored_hash(user_id)
        if stored is None:
            self._verify_password(password, dummy_hash)
            return False
        return self._verify_password(password, stored)

    def _fetch_stored_hash(self, user_id: str) -> str | None:
        """Fetch the stored password hash for user_id, or None."""
        out: dict[str, str | None] = {"val": None}

        def fetch():
            if self.kind == "postgres":
                cur = self.conn.execute(
                    "SELECT password_hash FROM users WHERE user_id = %s", (user_id,)
                )
            else:
                cur = self.conn.execute(
                    "SELECT password_hash FROM users WHERE user_id = ?", (user_id,)
                )
            row = cur.fetchone()
            out["val"] = row[0] if row else None

        self._safe(fetch)
        return out["val"]

    def user_score(self, user_id: str) -> dict | None:
        """Return {wins, losses, draws} for a user, or None if unknown."""
        if not user_id:
            return None
        out: dict[str, dict | None] = {"val": None}

        def fetch():
            if self.kind == "postgres":
                cur = self.conn.execute(
                    "SELECT wins, losses, draws FROM scores WHERE user_id = %s", (user_id,)
                )
            else:
                cur = self.conn.execute(
                    "SELECT wins, losses, draws FROM scores WHERE user_id = ?", (user_id,)
                )
            r = cur.fetchone()
            out["val"] = {"wins": r[0], "losses": r[1], "draws": r[2]} if r else None

        self._safe(fetch)
        return out["val"]

    def record_game(self, user: str, result: str, difficulty: str,
                    moves: list[int], duration_ms: int) -> None:
        col = "wins" if result == "you" else "losses" if result == "ai" else "draws"
        moves_json = json.dumps(moves)

        def fn():
            if self.kind == "postgres":
                # One transaction so games and scores never diverge.
                with self.conn.transaction():
                    self.conn.execute(
                        "INSERT INTO games (user_id, result, difficulty, moves, duration_ms) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (user, result, difficulty, moves_json, duration_ms))
                    self.conn.execute(
                        f"""
                        INSERT INTO scores (user_id, {col}) VALUES (%s, 1)
                        ON CONFLICT (user_id) DO UPDATE SET
                          {col} = scores.{col} + 1, updated_at = now()
                        """, (user,))
            else:
                try:
                    self.conn.execute(
                        "INSERT INTO games (user_id, result, difficulty, moves, duration_ms) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (user, result, difficulty, moves_json, duration_ms))
                    self.conn.execute(
                        f"""
                        INSERT INTO scores (user_id, {col}) VALUES (?, 1)
                        ON CONFLICT (user_id) DO UPDATE SET
                          {col} = scores.{col} + 1, updated_at = datetime('now')
                        """, (user,))
                    self.conn.commit()
                except Exception:
                    self.conn.rollback()
                    raise
        self._safe(fn)

    def leaderboard(self, limit: int = 15) -> list[dict]:
        rows = []

        def fn():
            nonlocal rows
            # Guests are stored under "guest:<name>" and never ranked.
            base = ("SELECT user_id, wins, losses, draws, "
                    "(wins+losses+draws) AS total FROM scores "
                    "WHERE substr(user_id, 1, 6) <> 'guest:' "
                    "ORDER BY wins DESC, total DESC LIMIT ")
            q = base + ("?" if self.kind == "sqlite" else "%s")
            cur = self.conn.execute(q, (limit,))
            rows = [dict(zip(["user_id", "wins", "losses", "draws", "total"], r))
                    for r in cur.fetchall()]
        self._safe(fn)
        return rows

    def recent_games(self, user: str, limit: int = 10) -> list[dict]:
        rows = []

        def fn():
            nonlocal rows
            q = ("SELECT id, result, difficulty, moves, duration_ms, created_at "
                 "FROM games WHERE user_id = ? ORDER BY id DESC LIMIT ?"
                 if self.kind == "sqlite" else
                 "SELECT id, result, difficulty, moves, duration_ms, created_at "
                 "FROM games WHERE user_id = %s ORDER BY id DESC LIMIT %s")
            cur = self.conn.execute(q, (user, limit))
            for r in cur.fetchall():
                row = dict(zip(["id", "result", "difficulty", "moves",
                                "duration_ms", "created_at"], r))
                row["moves"] = json.loads(row["moves"]) if isinstance(row["moves"], str) else row["moves"]
                if hasattr(row["created_at"], "isoformat"):
                    row["created_at"] = row["created_at"].isoformat()
                rows.append(row)
        self._safe(fn)
        return rows


def open_database() -> Database:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgres://", 1)
    return Database(url or None)

"""Connect Four game engine — shared by the trainer, the API, and the tests.

Board representation: numpy array of shape (ROWS, COLS) with values
0 = empty, 1 = player 1, 2 = player 2. Gravity: pieces fall to the
lowest empty cell of a column.
"""
from __future__ import annotations

import json

import numpy as np

ROWS = 6
COLS = 7
EMPTY = 0
P1, P2 = 1, 2
WINNING = 4

# (dr, dc) offsets for the four winning directions
_WIN_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


class GameError(Exception):
    """Raised for illegal moves or invalid board state."""


class Board:
    """A Connect Four board with move history."""

    def __init__(self, rows: int = ROWS, cols: int = COLS):
        if rows < WINNING or cols < WINNING:
            raise GameError(f"board must be at least {WINNING}x{WINNING}")
        self.rows = rows
        self.cols = cols
        self.state = np.zeros((rows, cols), dtype=np.uint8)
        self.to_move = P1
        self.history: list[int] = []

    # ------------------------------------------------------------------ state
    @property
    def done(self) -> bool:
        return bool(self.winner) or self.legal_moves() == []

    @property
    def winner(self) -> int | None:
        return self._find_winner()

    def legal_moves(self) -> list[int]:
        """Columns (0-based, left to right) that a piece could drop into."""
        return [c for c in range(self.cols) if self.state[0, c] == EMPTY]

    def _check(self) -> None:
        """Sanity-check the board: gravity must hold (no floating pieces).
        Row `rows-1` is the floor. Every column must be empties-on-top,
        pieces-on-bottom — i.e. no empty cell with a piece below it."""
        s = self.state
        for c in range(self.cols):
            seen_filled = False
            for r in range(self.rows):  # top -> bottom
                if s[r, c] != EMPTY:
                    seen_filled = True
                elif seen_filled:
                    raise GameError(f"floating piece: empty cell at row {r}, col {c} has a piece below it")

    def make_move(self, col: int) -> None:
        """Drop the current player's piece into `col`. Raises GameError if illegal."""
        self._check()
        col = int(col)
        if col not in self.legal_moves():
            raise GameError(f"column {col} is full (or out of range)")
        for r in range(self.rows - 1, -1, -1):
            if self.state[r, col] == EMPTY:
                self.state[r, col] = self.to_move
                self.history.append(col)
                break
        self.to_move = P2 if self.to_move == P1 else P1

    def undo(self) -> int:
        """Remove the last move. Returns the column that was undone.

        A move places its piece at the top of the stack (highest empty
        cell), so we remove the topmost filled cell of that column.
        """
        if not self.history:
            raise GameError("no moves to undo")
        col = self.history.pop()
        for r in range(self.rows):  # top -> bottom: topmost filled piece
            if self.state[r, col] != EMPTY:
                self.state[r, col] = EMPTY
                break
        self.to_move = P2 if self.to_move == P1 else P1
        return col

    def copy(self) -> "Board":
        """Return an independent copy of this position and history."""
        nb = Board(self.rows, self.cols)
        nb.state = self.state.copy()
        nb.to_move = self.to_move
        nb.history = list(self.history)
        return nb

    # ------------------------------------------------------------------- lines
    def _find_winner(self) -> int | None:
        s = self.state
        for r in range(self.rows):
            for c in range(self.cols):
                v = s[r, c]
                if v == EMPTY:
                    continue
                for dr, dc in _WIN_DIRS:
                    run = 1
                    rr, cc = r + dr, c + dc
                    while 0 <= rr < self.rows and 0 <= cc < self.cols and s[rr, cc] == v:
                        run += 1
                        rr += dr
                        cc += dc
                    if run >= WINNING:
                        return int(v)
        return None

    def winning_line(self, winner: int | None = None) -> list[tuple[int, int]] | None:
        """Return the four+ cells of a winning line, or None."""
        if winner is None:
            winner = self.winner
        if winner is None:
            return None
        s = self.state
        for r in range(self.rows):
            for c in range(self.cols):
                v = s[r, c]
                if v != winner:
                    continue
                for dr, dc in _WIN_DIRS:
                    cells = [(r, c)]
                    rr, cc = r + dr, c + dc
                    while 0 <= rr < self.rows and 0 <= cc < self.cols and s[rr, cc] == v:
                        cells.append((rr, cc))
                        rr += dr
                        cc += dc
                    if len(cells) >= WINNING:
                        return cells
        return None

    def column_occupied(self, col: int) -> int:
        """0 if column empty, else 1-based height (number of pieces)."""
        col = int(col)
        if not 0 <= col < self.cols:
            raise GameError(f"column {col} out of range")
        return int(np.count_nonzero(self.state[:, col]))

    # ------------------------------------------------------------------- I/O
    def to_json(self) -> dict:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "state": self.state.tolist(),
            "to_move": self.to_move,
            "winner": self.winner,
            "history": self.history,
            "legal_moves": self.legal_moves(),
        }

    @staticmethod
    def from_json(data: dict) -> "Board":
        rows, cols = int(data["rows"]), int(data["cols"])
        b = Board(rows, cols)
        b.state = np.array(data["state"], dtype=np.uint8)
        b.to_move = int(data.get("to_move", P1))
        b.history = [int(c) for c in data.get("history", [])]
        return b

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_json(), f)

    @staticmethod
    def load(path: str) -> "Board":
        with open(path) as f:
            return Board.from_json(json.load(f))

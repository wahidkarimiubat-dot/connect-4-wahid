"""Tests for the four-heuristic alpha-beta experiment module."""
import random

from connect4.game import Board
from connect4.heuristics import (BOARD_MASK, HEURISTICS, WINDOWS, choose_move,
                                 drop_bit, has_won, play_series,
                                 render_bits)
from connect4.heuristics import HeuristicAgent


def _bits_from_board(b: Board):
    p1 = p2 = 0
    for r in range(6):
        for c in range(7):
            v = int(b.state[r, c])
            bit = 1 << (7 * c + (5 - r))
            if v == 1:
                p1 |= bit
            elif v == 2:
                p2 |= bit
    return p1, p2


def test_window_count_and_bitboard_matches_rules():
    assert len(WINDOWS) == 69
    for seed in range(25):
        rng = random.Random(seed)
        b = Board()
        p1 = p2 = mask = 0
        while not b.done:
            col = rng.choice(b.legal_moves())
            bit = drop_bit(mask, col)
            if b.to_move == 1:
                p1 |= bit
            else:
                p2 |= bit
            mask |= bit
            b.make_move(col)
            assert has_won(p1) == (b.winner == 1)
            assert has_won(p2) == (b.winner == 2)
        assert (p1, p2) == _bits_from_board(b)


def test_all_heuristics_find_immediate_win_and_block():
    b = Board()
    for c in (3, 0, 4, 1, 5):
        b.make_move(c)
    p1, p2 = _bits_from_board(b)
    mask = p1 | p2
    for fn in HEURISTICS.values():
        c = choose_move(p1, mask, fn, depth=4, rng=random.Random(0))
        assert c in (2, 6)          # P1 completes four on either side

    b = Board()
    for c in (0, 5, 1, 6, 2):
        b.make_move(c)
    p1, p2 = _bits_from_board(b)
    mask = p1 | p2
    for fn in HEURISTICS.values():
        c = choose_move(p2, mask, fn, depth=4, rng=random.Random(0))
        assert c == 3               # P2 must block P1's bottom-row threat


def test_round_series_and_agent_adapter():
    for name in HEURISTICS:
        res = play_series(name, "H1_center", games=2, depth=2, seed=0)
        assert sum(res.values()) == 2
        agent = HeuristicAgent(name, depth=2)
        b = Board()
        col = agent(b, random.Random(0))
        assert col in b.legal_moves()
    out = render_bits(1 << 3, 1 << 4)
    assert "X" in out and "O" in out and "." in out
    assert BOARD_MASK == sum(0x3F << (7 * c) for c in range(7))

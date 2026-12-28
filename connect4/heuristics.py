"""Alpha-beta minimax agents with four hand-designed evaluation functions.

This module powers the controlled CSE 4383 heuristic study.  The production
web AI in ``connect4.mcts`` is intentionally separate; here all four agents
share the same bitboard game tree and alpha-beta search so the measured
differences come only from the evaluation functions.

Heuristics (all evaluate from the side-to-move's perspective):
  H1 Centre Dominance   -- weighted centre columns + vertical adjacency.
  H2 Window Potential   -- classic 4-cell window scoring.
  H3 Threat & Fork      -- immediate wins, playable threats, open threes/forks.
  H4 Parity & Defence   -- odd-row strategy, centre control, defensive windows.

Bit layout: seven columns of seven bits each (six playable rows + one sentinel
bit), so columns do not overflow into each other.  Bit ``7*c + r`` is column
``c``, row ``r`` counted from the floor.
"""
from __future__ import annotations

import random
from typing import Callable

ROWS, COLS = 6, 7

COL_MASK = tuple(0x3F << (7 * c) for c in range(COLS))
BOTTOM_MASK = tuple(1 << (7 * c) for c in range(COLS))
TOP_BIT = tuple(1 << (7 * c + 5) for c in range(COLS))
BOARD_MASK = sum(COL_MASK)
CENTER_MASK = COL_MASK[3]
EDGE_MASK = COL_MASK[0] | COL_MASK[6]
ROW_MASK = tuple(sum(1 << (7 * c + r) for c in range(COLS)) for r in range(ROWS))
ODD_ROW_MASK = ROW_MASK[1] | ROW_MASK[3] | ROW_MASK[5]
EVEN_ROW_MASK = ROW_MASK[0] | ROW_MASK[2] | ROW_MASK[4]
COL_ORDER = (3, 2, 4, 1, 5, 0, 6)

WIN_SCORE = 1_000_000
_EPS = 1e-9

WINDOW_WEIGHTS = (0, 1, 4, 16, 1000)
DEFENSIVE_WEIGHTS = (0, 1, 4, 12, 1000)


def _build_windows() -> tuple[int, ...]:
    windows: list[int] = []
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + dr * i, c + dc * i) for i in range(4)]
                if all(0 <= rr < ROWS and 0 <= cc < COLS for rr, cc in cells):
                    windows.append(sum(1 << (7 * cc + rr) for rr, cc in cells))
    return tuple(windows)


WINDOWS = _build_windows()  # exactly 69 four-cell lines


def legal_columns(mask: int) -> list[int]:
    return [c for c in COL_ORDER if not (mask & TOP_BIT[c])]


def drop_bit(mask: int, col: int) -> int:
    return (mask + BOTTOM_MASK[col]) & COL_MASK[col]


def has_won(bits: int) -> bool:
    m = bits & (bits >> 7)
    if m & (m >> 14):
        return True
    m = bits & (bits >> 1)
    if m & (m >> 2):
        return True
    m = bits & (bits >> 6)
    if m & (m >> 12):
        return True
    m = bits & (bits >> 8)
    if m & (m >> 16):
        return True
    return False


def _winning_moves(player: int, mask: int) -> int:
    n = 0
    for c in legal_columns(mask):
        if has_won(player | drop_bit(mask, c)):
            n += 1
    return n


# ---------------------------------------------------------------- heuristics
def eval_centre(pos: int, opp: int, mask: int) -> float:
    """H1: Centre Dominance.

    Rewards weighted central columns (3,2,4,1,5,0,6 -> 4,3,2,1 weights) and
    vertically adjacent friendly pieces.  Cheap, greedy-positional baseline.
    """
    weights = (1, 2, 3, 4, 3, 2, 1)
    score = 0
    for c, w in enumerate(weights):
        score += w * ((pos & COL_MASK[c]).bit_count()
                      - (opp & COL_MASK[c]).bit_count())
    score += 2 * ((pos & (pos >> 1)).bit_count()
                  - (opp & (opp >> 1)).bit_count())
    return float(score)


def eval_windows(pos: int, opp: int, mask: int) -> float:
    """H2: Window Potential.

    Scores all 69 four-cell windows: an uncontested window is worth 1/4/16/1000
    for 1/2/3/4 of the side's own pieces; opponent windows count negatively.
    Centre pieces add a small tie-breaker.
    """
    score = 0
    for w in WINDOWS:
        p = (w & pos).bit_count()
        o = (w & opp).bit_count()
        if p and not o:
            score += WINDOW_WEIGHTS[p]
        elif o and not p:
            score -= WINDOW_WEIGHTS[o]
    score += 3 * ((pos & CENTER_MASK).bit_count()
                  - (opp & CENTER_MASK).bit_count())
    return float(score)


def eval_threats(pos: int, opp: int, mask: int) -> float:
    """H3: Threat & Fork.

    Counts immediate winning drops for both players, strong open-three windows,
    and rewards double threats (forks) that cannot be blocked with one move.
    """
    own_wins = _winning_moves(pos, mask)
    opp_wins = _winning_moves(opp, mask)
    score = 90 * own_wins - 110 * opp_wins
    if own_wins >= 2:
        score += 300
    if opp_wins >= 2:
        score -= 360

    # Playable immediate threats are already counted above; here count
    # uncontested three-in-window lines (open threes) for the two sides.
    own_three = opp_three = 0
    for w in WINDOWS:
        p = (w & pos).bit_count()
        o = (w & opp).bit_count()
        if p == 3 and o == 0:
            own_three += 1
        elif o == 3 and p == 0:
            opp_three += 1
    score += 18 * own_three - 22 * opp_three
    score += 2 * ((pos & CENTER_MASK).bit_count()
                  - (opp & CENTER_MASK).bit_count())
    return float(score)


def eval_parity_defence(pos: int, opp: int, mask: int) -> float:
    """H4: Parity & Defence.

    Uses the odd/even-row strategic idea (odd rows from the floor are more
    valuable), strong centre weighting, and loss-averse window scoring where
    opponent threats are penalised more heavily than own threats are rewarded.
    """
    score = 0.0
    score += 9 * ((pos & ODD_ROW_MASK).bit_count()
                  - (opp & ODD_ROW_MASK).bit_count())
    score += 2 * ((pos & EVEN_ROW_MASK).bit_count()
                  - (opp & EVEN_ROW_MASK).bit_count())
    weights = (1, 2, 3, 5, 3, 2, 1)
    for c, w in enumerate(weights):
        score += w * ((pos & COL_MASK[c]).bit_count()
                      - (opp & COL_MASK[c]).bit_count())
    score -= 2 * ((pos & EDGE_MASK).bit_count()
                  - (opp & EDGE_MASK).bit_count())

    for w in WINDOWS:
        p = (w & pos).bit_count()
        o = (w & opp).bit_count()
        if p and not o:
            score += WINDOW_WEIGHTS[p]
        elif o and not p:
            score -= DEFENSIVE_WEIGHTS[o]
    return float(score)


HEURISTICS: dict[str, Callable[[int, int, int], float]] = {
    "H1_center": eval_centre,
    "H2_window": eval_windows,
    "H3_threat": eval_threats,
    "H4_parity": eval_parity_defence,
}


# ------------------------------------------------------------------- search
def _search(pos: int, opp: int, mask: int, depth: int,
            alpha: float, beta: float, eval_fn, ply: int) -> float:
    if depth == 0:
        return eval_fn(pos, opp, mask)

    best = -float("inf")
    any_move = False
    for c in legal_columns(mask):
        any_move = True
        bit = drop_bit(mask, c)
        new_mask = mask | bit
        new_pos = pos | bit
        if has_won(new_pos):
            score = WIN_SCORE - ply
        elif new_mask == BOARD_MASK:
            score = 0.0
        else:
            score = -_search(opp, new_pos, new_mask, depth - 1,
                             -beta, -alpha, eval_fn, ply + 1)
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return 0.0 if not any_move else best


def choose_move(pos: int, mask: int, eval_fn, depth: int = 4,
                rng: random.Random | None = None) -> int:
    """Choose a column with alpha-beta minimax and the given leaf evaluation."""
    rng = rng if rng is not None else random.Random()
    if mask == BOARD_MASK:
        raise ValueError("board is full")

    best_score = -float("inf")
    best_cols: list[int] = []
    alpha = -float("inf")
    for c in legal_columns(mask):
        bit = drop_bit(mask, c)
        new_mask = mask | bit
        new_pos = pos | bit
        if has_won(new_pos):
            score = float(WIN_SCORE)
        elif new_mask == BOARD_MASK:
            score = 0.0
        else:
            score = -_search(mask ^ pos, new_pos, new_mask, depth - 1,
                             -float("inf"), -alpha, eval_fn, 1)
        if score > best_score + _EPS:
            best_score = score
            best_cols = [c]
        elif abs(score - best_score) <= _EPS:
            best_cols.append(c)
        if best_score > alpha:
            alpha = best_score
    return rng.choice(best_cols)


def play_heuristic_game(a_name: str, b_name: str, depth: int = 4,
                        rng: random.Random | None = None,
                        a_first: bool = True) -> tuple[int, int, int]:
    """Return (winner, moves, plies). winner is 1 for P1, 2 for P2, 0 draw."""
    rng = rng if rng is not None else random.Random()
    p1, p2 = 0, 0
    mask = 0
    to_move = 1
    plies = 0
    while mask != BOARD_MASK:
        pos, opp = (p1, p2) if to_move == 1 else (p2, p1)
        name = a_name if ((to_move == 1) == a_first) else b_name
        c = choose_move(pos, mask, HEURISTICS[name], depth=depth, rng=rng)
        bit = drop_bit(mask, c)
        if to_move == 1:
            p1 |= bit
            if has_won(p1):
                return 1, c, plies + 1
        else:
            p2 |= bit
            if has_won(p2):
                return 2, c, plies + 1
        mask |= bit
        plies += 1
        to_move = 2 if to_move == 1 else 1
    return 0, 0, plies


def play_series(a_name: str, b_name: str, games: int = 100,
                depth: int = 4, seed: int = 0) -> dict:
    """Play `games` AI-vs-AI games, alternating who starts, and tally results."""
    rng = random.Random(seed)
    a_wins = b_wins = draws = 0
    for g in range(games):
        a_first = (g % 2 == 0)
        winner, _, _ = play_heuristic_game(a_name, b_name, depth=depth,
                                           rng=rng, a_first=a_first)
        if winner == 0:
            draws += 1
        elif (winner == 1) == a_first:
            a_wins += 1
        else:
            b_wins += 1
    return {"a": a_wins, "b": b_wins, "draws": draws}


def round_robin(games: int = 100, depth: int = 4, seed: int = 2026,
                verbose: bool = True) -> dict:
    """Play every pair of heuristics over `games` games and return results."""
    results: dict[str, dict] = {}
    names = list(HEURISTICS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = play_series(a, b, games=games, depth=depth, seed=seed)
            key = f"{a} vs {b}"
            results[key] = res
            if verbose:
                print(f"{a:>10s} vs {b:<10s}  A {res['a']:3d}  "
                      f"B {res['b']:3d}  draws {res['draws']:3d}")
    return results


def aggregate_results(results: dict) -> dict[str, dict[str, int]]:
    """Sum each heuristic's wins/losses/draws over all of its pairings."""
    names = list(HEURISTICS)
    table = {n: {"wins": 0, "losses": 0, "draws": 0, "games": 0} for n in names}
    for key, res in results.items():
        a, b = key.split(" vs ")
        table[a]["wins"] += res["a"]
        table[a]["losses"] += res["b"]
        table[a]["draws"] += res["draws"]
        table[b]["wins"] += res["b"]
        table[b]["losses"] += res["a"]
        table[b]["draws"] += res["draws"]
        for n in (a, b):
            table[n]["games"] += res["a"] + res["b"] + res["draws"]
    return table


def _bit_index(col: int, row: int) -> int:
    return 7 * (col - 1) + row


def render_bits(pos: int, opp: int) -> str:
    """Render a bitboard as text; row 6 (top) down to row 1 (floor)."""
    lines = []
    for r in range(ROWS - 1, -1, -1):
        cells = []
        for c in range(COLS):
            bit = 1 << (7 * c + r)
            cells.append("X" if pos & bit else "O" if opp & bit else ".")
        lines.append(" ".join(cells))
    lines.append("1 2 3 4 5 6 7")
    return "\n".join(lines)


def play_human(name: str, depth: int = 4, human_first: bool = True,
               rng: random.Random | None = None) -> None:
    """Interactive command-line game: human (X = 1) vs heuristic `name` (O)."""
    if name not in HEURISTICS:
        raise ValueError(f"unknown heuristic {name}; choose from {list(HEURISTICS)}")
    rng = rng if rng is not None else random.Random()
    human = 0
    ai = 0
    mask = 0
    human_turn = human_first
    while mask != BOARD_MASK:
        print("\n" + render_bits(human, ai))
        if human_turn:
            raw = input("Your move (1-7, q to quit): ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                print("Game abandoned.")
                return
            try:
                col = int(raw) - 1
            except ValueError:
                continue
            if col not in legal_columns(mask):
                print("Illegal column, try again.")
                continue
            bit = drop_bit(mask, col)
            human |= bit
            mask |= bit
            if has_won(human):
                print("\n" + render_bits(human, ai))
                print("You win!")
                return
            human_turn = False
        else:
            col = choose_move(ai, mask, HEURISTICS[name], depth=depth, rng=rng)
            bit = drop_bit(mask, col)
            ai |= bit
            mask |= bit
            print(f"AI ({name}) plays column {col + 1}")
            if has_won(ai):
                print("\n" + render_bits(human, ai))
                print("AI wins!")
                return
            human_turn = True
        if mask == BOARD_MASK:
            print("\n" + render_bits(human, ai))
            print("Draw!")
            return


class HeuristicAgent:
    """Adapter with the same ``(board, rng) -> col`` contract as evaluate.py."""

    def __init__(self, name: str, depth: int = 4):
        if name not in HEURISTICS:
            raise ValueError(f"unknown heuristic: {name}")
        self.name = name
        self.depth = depth

    def __call__(self, board, rng: random.Random) -> int:
        if board.to_move == 1:
            pos = 0
            opp = 0
            for r in range(ROWS):
                for c in range(COLS):
                    v = int(board.state[r, c])
                    bit = 1 << (7 * c + (ROWS - 1 - r))
                    if v == 1:
                        pos |= bit
                    elif v == 2:
                        opp |= bit
        else:
            pos = 0
            opp = 0
            for r in range(ROWS):
                for c in range(COLS):
                    v = int(board.state[r, c])
                    bit = 1 << (7 * c + (ROWS - 1 - r))
                    if v == 2:
                        pos |= bit
                    elif v == 1:
                        opp |= bit
        mask = pos | opp
        return choose_move(pos, mask, HEURISTICS[self.name],
                           depth=self.depth, rng=rng)


def _main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(
        description="Four-heuristic Connect Four experiment (alpha-beta minimax)")
    ap.add_argument("--games", type=int, default=100,
                    help="games per pairing in round-robin mode")
    ap.add_argument("--depth", type=int, default=4,
                    help="alpha-beta search depth in plies")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--play", choices=list(HEURISTICS), default=None,
                    help="play interactively against the chosen heuristic")
    ap.add_argument("--human-first", action="store_true", default=True)
    ap.add_argument("--ai-first", dest="human_first", action="store_false")
    args = ap.parse_args(argv)

    if args.play:
        play_human(args.play, depth=args.depth, human_first=args.human_first)
        return
    results = round_robin(games=args.games, depth=args.depth, seed=args.seed)
    print("\nAggregate standings (all pairings):")
    agg = aggregate_results(results)
    for name, s in sorted(agg.items(), key=lambda kv: (kv[1]["wins"] - kv[1]["losses"]),
                          reverse=True):
        ratio = (s["wins"] / (s["wins"] + s["losses"])) if (s["wins"] + s["losses"]) else 0.0
        print(f"  {name:10s}  W={s['wins']:3d}  L={s['losses']:3d}  "
              f"D={s['draws']:3d}  win%={100 * ratio:5.1f}%")


if __name__ == "__main__":
    _main()

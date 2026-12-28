"""Head-to-head evaluation harness for the Connect Four agents.

Usage:
    python -m connect4.evaluate --games 20 --sims 40 [--seed 1]

Plays every pair of agents (MCTS, greedy net, centre/block heuristic, random)
and reports wins/losses/draws, alternating who moves first.
"""
from __future__ import annotations

import argparse
import random

from .game import Board, P1
from .mcts import run_mcts
from .net import ConnectFourNet, pick_column
from .train import _heuristic_col


def random_agent(board: Board, rng: random.Random) -> int:
    return rng.choice(board.legal_moves())


def heuristic_agent(board: Board, rng: random.Random) -> int:
    return _heuristic_col(board, board.to_move)


def greedy_agent(net: ConnectFourNet):
    return lambda board, rng: pick_column(net, board)


def mcts_agent(net: ConnectFourNet, sims: int = 40):
    def act(board: Board, rng: random.Random) -> int:
        col, _, _ = run_mcts(net, board, num_simulations=sims)
        return col
    return act


def play_match(agent_a, agent_b, games: int = 20, seed: int = 0) -> dict:
    """Alternate who moves first; returns {"a": wins, "b": wins, "draws": n}."""
    rng = random.Random(seed)
    res = {"a": 0, "b": 0, "draws": 0}
    for g in range(games):
        a_first = g % 2 == 0
        b = Board()
        while not b.done:
            if (b.to_move == P1) == a_first:
                col = agent_a(b, rng)
            else:
                col = agent_b(b, rng)
            b.make_move(int(col))
        w = b.winner
        if w is None:
            res["draws"] += 1
        elif (w == P1) == a_first:
            res["a"] += 1
        else:
            res["b"] += 1
    return res


def main(argv: list[str] | None = None) -> None:
    from model import get_net, model_trained

    ap = argparse.ArgumentParser(description="Head-to-head agent evaluation")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    net = get_net() if model_trained() else ConnectFourNet().eval()
    agents = {
        "mcts": mcts_agent(net, args.sims),
        "greedy": greedy_agent(net),
        "heuristic": heuristic_agent,
        "random": random_agent,
    }
    names = list(agents)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = play_match(agents[a], agents[b], games=args.games, seed=args.seed)
            print(f"{a:>9} vs {b:<9} A {r['a']:3d}  B {r['b']:3d}  draws {r['draws']:3d}")


if __name__ == "__main__":
    main()

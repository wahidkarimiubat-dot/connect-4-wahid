"""Monte Carlo Tree Search guided by the neural network.

MCTS is where the AI actually *thinks*. Given a board it runs a fixed
number of playouts. Each playout descends the tree with PUCT (mean Q +
prior bonus) until it reaches a leaf, the network evaluates the leaf
(value head: P(the to-move player wins); move head: priors for children),
and the result is backpropagated.

Node bookkeeping:
  * each node's `q` is the mean win probability *for the player to move
    AT THAT NODE* (in [0, 1]).
  * from a parent's view the value of taking child c is `1 - c.q`
    (the opponent's win probability, negated), so PUCT scores children by
        (1 - c.q) + c_puct * c.p * sqrt(N_node) / (1 + c.n).

Before a node is expanded, tactical candidates are filtered: an immediate
win is always taken, and if the opponent can win next move, only the blocking
columns are considered. This prevents a weak neural prior from overlooking
one-ply wins or losses.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .game import Board, P1, P2, WINNING
from .net import ConnectFourNet, encode_board


class Node:
    """One MCTS node. `board` is the position AFTER the move that led here."""

    __slots__ = ("board", "p", "q", "n", "children", "parent")

    def __init__(self, board: Board, p: float = 0.0, parent: "Node | None" = None):
        self.board = board
        self.p = p                    # prior: network move-head prob of this move
        self.q = 0.0                  # mean win prob for the to-move player here
        self.n = 0                    # visit count
        self.children: dict[int, Node] = {}
        self.parent = parent


def _would_win(board: Board, col: int, player: int) -> bool:
    """True if `player` would complete four by dropping in `col`."""
    s = board.state
    landing = None
    for r in range(board.rows - 1, -1, -1):
        if s[r, col] == 0:
            landing = r
            break
    if landing is None:
        return False
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        run = 1
        for sign in (-1, 1):
            rr, cc = landing + dr * sign, col + dc * sign
            while 0 <= rr < board.rows and 0 <= cc < board.cols and s[rr, cc] == player:
                run += 1
                rr += dr * sign
                cc += dc * sign
        if run >= WINNING:
            return True
    return False


def _tactical_moves(board: Board) -> list[int]:
    """Immediate wins first; otherwise forced blocks; otherwise all legal moves."""
    legal = board.legal_moves()
    wins = [c for c in legal if _would_win(board, c, board.to_move)]
    if wins:
        return wins
    opponent = P2 if board.to_move == P1 else P1
    blocks = [c for c in legal if _would_win(board, c, opponent)]
    return blocks if blocks else legal


def _eval_batch(net: ConnectFourNet, boards: list[Board],
                device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Network-forward a batch of boards.

    Returns (move_logits [B, 7], values [B]) where values are
    P(the to-move player of each board wins), in [0, 1].
    """
    x = torch.stack([encode_board(b) for b in boards]).to(device, non_blocking=True)
    with torch.inference_mode():
        moves, values = net(x)
    return moves.cpu().numpy(), values.cpu().numpy()


def run_mcts(net: ConnectFourNet, board: Board,
             num_simulations: int = 300, c_puct: float = 1.5,
             device: torch.device | None = None,
             root_noise: bool = False, dirichlet_alpha: float = 0.3,
             noise_eps: float = 0.25,
             rng: np.random.Generator | None = None
             ) -> tuple[int, Node, float]:
    """Plan from `board`.

    Returns (best_column, root_node, elapsed_seconds). The root node is
    returned so callers can derive a visit-count policy for training data.
    `root_noise` mixes Dirichlet noise into the root priors (self-play only).
    """
    if board.done:
        raise ValueError("cannot plan from a finished game")
    legal = board.legal_moves()
    if not legal:
        raise ValueError("no legal moves available")
    root_legal = _tactical_moves(board)
    device = device or torch.device("cpu")
    noise = None
    if root_noise:
        noise = (dirichlet_alpha, noise_eps,
                 rng if rng is not None else np.random.default_rng())

    root = Node(board)
    t0 = time.perf_counter()

    for _ in range(num_simulations):
        # ---- SELECTION: descend with PUCT until a leaf ----
        node = root
        while node.children:
            best, best_score = None, -1e9
            for col, child in node.children.items():
                value_parent_view = 1.0 - child.q
                score = value_parent_view + c_puct * child.p * math.sqrt(node.n) / (1 + child.n)
                if score > best_score:
                    best, best_score = child, score
            node = best

        b = node.board
        # ---- LEAF: terminal? network? ----
        if b.done:
            winner = b.winner
            v = 0.5 if winner is None else (1.0 if winner == b.to_move else 0.0)
            _backprop(node, v)
        else:
            move_logits, values = _eval_batch(net, [b], device)
            v = float(values[0])
            _expand(node, b, move_logits[0], v,
                    noise=noise if node is root else None,
                    legal=root_legal if node is root else None)
            _backprop(node, v)

    elapsed = time.perf_counter() - t0
    if not root.children:
        return root_legal[0], root, elapsed
    best_col = int(max(root.children, key=lambda c: root.children[c].n))
    return best_col, root, elapsed


def _expand(node: Node, b: Board, move_logits: np.ndarray, value: float,
            noise: tuple[float, float, np.random.Generator] | None = None,
            legal: list[int] | None = None):
    """Create one child per candidate move of `b`, storing network-prior p."""
    if legal is None:
        legal = _tactical_moves(b)
    if not legal:
        return
    s = np.asarray([move_logits[c] for c in legal], dtype=np.float32)
    s = s - s.max()
    e = np.exp(s)
    z = e.sum() or 1e-9
    pmap = {legal[i]: float(e[i] / z) for i in range(len(legal))}

    if noise is not None and node.parent is None and node.n == 0:
        alpha, eps, gen = noise
        g = gen.dirichlet(np.full(len(legal), alpha))
        for i, col in enumerate(legal):
            pmap[col] = (1.0 - eps) * pmap[col] + eps * float(g[i])

    # value is from b.to_move's view; every child has the opposite mover,
    # so the child's own-perspective value is (1 - value). Terminal children
    # get their exact result immediately so search prefers forced wins/blocks.
    child_q = 1.0 - value
    for col in legal:
        nb = b.copy()
        nb.make_move(col)
        child = Node(nb, p=pmap[col], parent=node)
        if nb.done:
            if nb.winner is None:
                child.q = 0.5
            else:
                child.q = 1.0 if nb.winner == nb.to_move else 0.0
        else:
            child.q = child_q
        node.children[col] = child


def _backprop(node: Node, value_node_view: float):
    """Walk up the parent chain; flip the perspective at every level."""
    cur = node
    v = value_node_view
    while cur is not None:
        cur.n += 1
        cur.q += (v - cur.q) / cur.n
        v = 1.0 - v
        cur = cur.parent


def policy_from_mcts(root: Node, temperature: float = 1.0) -> np.ndarray:
    """Turn root visit counts into a 7-wide probability vector over columns.

    p_i = (visits_i + 1) ** (1/T) normalised over all 7 columns.
    Unvisited (but legal) columns keep a small mass; temperature sharpens
    the distribution toward argmax.
    """
    full = np.zeros(7, dtype=np.float64)
    exp = 1.0 / max(temperature, 1e-4)
    for c in range(7):
        if c in root.children:
            full[c] = (root.children[c].n + 1.0) ** exp
    total = full.sum() or 1.0
    return (full / total).astype(np.float32)

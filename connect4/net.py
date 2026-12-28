"""Neural network for Connect Four.

Input : the board rendered as two 6x7 planes stacked with a constant "current
        player to move" plane  ->  (3, 6, 7), normalized to [-1, 1].
Output: a 7-vector of raw move scores ("move logits") plus a scalar
        "game value" = P(current player to move wins from here).

A small ResNet is used; it's cheap enough to train on CPU in a few minutes
while being strong enough to beat a random player comfortably.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

from .game import COLS, P1, P2, EMPTY, Board


def encode_board(board: Board) -> torch.Tensor:
    """Encode a board state as a (3, rows, cols) tensor in [-1, 1].

    Plane 0: 1 where a P1 piece sits, -1 elsewhere (in that plane)
    Plane 1: 1 where a P2 piece sits, -1 elsewhere
    Plane 2: 1 if P1 to move, -1 if P2 to move
    """
    s = torch.as_tensor(board.state, dtype=torch.int64)
    p1 = torch.where(s == P1, torch.ones_like(s, dtype=torch.float32),
                     torch.full_like(s, -1.0, dtype=torch.float32))
    p2 = torch.where(s == P2, torch.ones_like(s, dtype=torch.float32),
                     torch.full_like(s, -1.0, dtype=torch.float32))
    to_move = torch.full(tuple(s.shape), -1.0 if board.to_move == P2 else 1.0,
                         dtype=torch.float32)
    return torch.stack([p1, p2, to_move])  # (3, 6, 7)


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(ch)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.conv1(x))
        h = torch.relu(h)
        h = self.conv2(h)
        h = self.bn2(h) + x
        return torch.relu(h)


class ConnectFourNet(nn.Module):
    def __init__(self, channels: int = 96):
        super().__init__()
        c = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
            ResBlock(c),
            ResBlock(c),
            nn.Conv2d(c, c, 3, padding=0),   # 6x7 -> 4x5
            nn.BatchNorm2d(c), nn.ReLU(),
        )
        trunk_in = c * 4 * 5
        self.trunk = nn.Sequential(
            nn.Flatten(),
            nn.Linear(trunk_in, 256), nn.ReLU(),
        )
        self.head_moves = nn.Linear(256, COLS)
        self.head_value = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor):
        t = self.trunk(self.features(x))
        moves = self.head_moves(t)                      # (N, 7) raw move scores
        value = torch.sigmoid(self.head_value(t)).squeeze(-1)  # (N,) P(to_move wins)
        return moves, value


def load_or_init(path: str | None) -> tuple[ConnectFourNet, bool]:
    """Load a checkpoint if available, else build a fresh network.

    Returns (net, was_trained). `was_trained` is True when a checkpoint file
    actually existed on disk.
    """
    net = ConnectFourNet()
    if path and os.path.exists(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        net.eval()
        return net, True
    return net, False


# --- tiny helper for the API / CLI ----------------------------------------

def pick_column(net: ConnectFourNet, board: Board,
                temperature: float = 0.0,
                legal: list[int] | None = None) -> int:
    """Pick a column to move.  temperature=0 -> argmax of the move head,
    temperature>0 -> softmax sampling over legal moves only."""
    if legal is None:
        legal = board.legal_moves()
    if not legal:
        raise ValueError("no legal moves")
    with torch.no_grad():
        x = encode_board(board).unsqueeze(0)
        moves, _ = net(x)
        scores = moves[0]
        s = torch.tensor([scores[c] for c in legal])
        if temperature <= 0:
            return int(legal[int(s.argmax())])
        p = torch.softmax(s / max(temperature, 1e-4), dim=0)
        idx = int(torch.multinomial(p, 1).item())
        return int(legal[idx])

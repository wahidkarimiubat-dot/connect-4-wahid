"""Train the Connect Four network by self-play with MCTS.

Each game:
  * both sides play by running MCTS (the "engine") with root Dirichlet noise
    and a temperature schedule, collecting (board, MCTS policy, outcome).
  * the loss is  (policy CE against the MCTS visit distribution)
              +  (value MSE against +/-1 game outcome for the to-move side).
  * every position is also mirrored horizontally (free data doubling).

After enough games the saved checkpoint plays Connect Four well.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .game import P1, P2, Board
from .mcts import policy_from_mcts, run_mcts
from .net import ConnectFourNet, encode_board


class _Batch:
    def __init__(self):
        self.x: list[torch.Tensor] = []
        self.pi: list[torch.Tensor] = []     # MCTS policy (7,)
        self.v: list[float] = []             # +/-1 game outcome for to-move side


def _play_game(net: ConnectFourNet, mcts_depth: int,
               temperature: float = 1.0,
               device: torch.device | None = None,
               rng: np.random.Generator | None = None
               ) -> list[tuple[torch.Tensor, np.ndarray, int]]:
    """Play one full self-play game.

    Both sides use MCTS with root noise; the sampling temperature is 1.0 for
    the opening plies and sharpens afterwards. Returns a list of
    (x_tensor, mcts_policy, outcome_sign) where outcome_sign is +1 if the
    to-move player at that position won, -1 if they lost, 0 for a draw.
    """
    rng = rng if rng is not None else np.random.default_rng()
    b = Board()
    targets: list[tuple[torch.Tensor, np.ndarray, int]] = []
    while not b.done:
        tau = temperature if len(b.history) < 10 else min(temperature, 0.25)
        col, root, _ = run_mcts(net, b, num_simulations=mcts_depth,
                                 device=device, root_noise=True, rng=rng)
        pi = policy_from_mcts(root, temperature=tau)
        legal = b.legal_moves()
        pi[~np.isin(np.arange(7), legal)] = 0.0   # zero illegal moves
        probs = pi.astype(np.float64)
        total = float(probs.sum())
        if total > 0:
            probs /= total
            col = int(rng.choice(len(probs), p=probs))
        x = encode_board(b)
        b.make_move(col)
        targets.append((x, pi, 0))  # fill outcome after the game
    winner = b.winner
    for i, (x, pi, _) in enumerate(targets):
        mover = P1 if i % 2 == 0 else P2
        if winner is None:
            outcome = 0
        elif winner == mover:
            outcome = 1
        else:
            outcome = -1
        targets[i] = (x, pi, outcome)
    return targets


def _train_epoch(net: ConnectFourNet, data: _Batch,
                 lr: float = 1e-3, device: torch.device | None = None,
                 weight_decay: float = 1e-4,
                 optimizer: torch.optim.Optimizer | None = None) -> float:
    """One pass over the batch; returns average loss."""
    device = device or torch.device("cpu")
    net = net.to(device)
    X = torch.stack(data.x).to(device)
    PI = torch.stack(data.pi).to(device)
    V = torch.tensor(data.v, dtype=torch.float32).to(device)

    ds = TensorDataset(X, PI, V)
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    opt = optimizer or torch.optim.Adam(net.parameters(), lr=lr,
                                        weight_decay=weight_decay)
    net.train()
    total, n = 0.0, 0
    for x, pi, v in dl:
        moves, value = net(x)
        log_p = torch.log_softmax(moves, dim=1)
        policy_loss = -(pi.clamp_min(1e-8) * log_p).sum(dim=1).mean()
        value_loss = torch.nn.functional.mse_loss(2.0 * value - 1.0, v)
        loss = policy_loss + value_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        n += 1
    net.eval()
    return total / max(n, 1)


def train_greedy(num_games: int = 200, mcts_depth: int = 20,
                 lr: float = 1e-3, device: torch.device | None = None,
                 out_path: str | None = None,
                 save_every: int = 40,
                 log_every: int = 10,
                 max_replay: int = 20_000,
                 seed: int | None = None,
                 on_progress=None) -> tuple[ConnectFourNet, float]:
    """Self-play training loop with mirror augmentation and a replay cap.

    Returns (net, final_average_loss). For a stronger model raise
    num_games / mcts_depth; use seed for reproducible runs.
    """
    device = device or torch.device("cpu")
    rng = np.random.default_rng(seed)
    if seed is not None:
        torch.manual_seed(seed)
    net = ConnectFourNet()
    batch = _Batch()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.97)
    avg_loss = 0.0
    t0 = time.time()
    for i in range(num_games):
        targets = _play_game(net, mcts_depth=mcts_depth, device=device, rng=rng)
        for x, pi, outcome in targets:
            for aug_x, aug_pi in ((x, pi),
                                  (torch.flip(x, dims=[2]), np.ascontiguousarray(pi[::-1]))):
                batch.x.append(aug_x)
                batch.pi.append(torch.as_tensor(aug_pi, dtype=torch.float32))
                batch.v.append(float(outcome))
        if len(batch.x) > max_replay:
            cut = len(batch.x) - max_replay
            del batch.x[:cut]
            del batch.pi[:cut]
            del batch.v[:cut]
        if i > 0 and i % save_every == 0:
            avg_loss = _train_epoch(net, batch, device=device, optimizer=opt)
            sched.step()
        if i % log_every == 0:
            print(f"[train] game {i:4d}  batch={len(batch.x):6d}  "
                  f"loss={avg_loss:.4f}  ({i/(max(time.time()-t0,1e-9)*60):.1f} gpm)")
        if on_progress:
            on_progress(i, num_games, avg_loss)
    avg_loss = _train_epoch(net, batch, device=device, optimizer=opt)
    if out_path:
        torch.save(net.state_dict(), out_path)
    return net, avg_loss


# ----------------------------------------------------------------------
# Heuristic used by the evaluator / quick agents. It takes an immediate
# win, blocks an immediate loss, and otherwise prefers the centre.
# ----------------------------------------------------------------------

def _heuristic_col(b: Board, me: int) -> int:
    opp = P2 if me == P1 else P1
    # 1. take a winning move
    for c in b.legal_moves():
        b2 = b.copy(); b2.make_move(c)
        if b2.winner == me:
            return c
    # 2. block opponent's win
    for c in b.legal_moves():
        b2 = b.copy()
        b2.to_move = opp
        b2.make_move(c)
        if b2.winner == opp:
            return c
    # 3. otherwise: prefer the centre
    legal = b.legal_moves()
    c = (b.cols - 1) // 2
    if c in legal:
        return c
    return legal[0]


# ----------------------------------------------------------------------
# CLI:  python -m connect4.train --games 60 --depth 15 --out model.pt
# ----------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Train the Connect Four model by MCTS self-play")
    ap.add_argument("--games", type=int, default=60, help="self-play games per round")
    ap.add_argument("--depth", type=int, default=15, help="MCTS simulations per move")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-replay", type=int, default=20_000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "model.pt"))
    ap.add_argument("--save-every", type=int, default=20)
    args = ap.parse_args(argv)
    net, loss = train_greedy(num_games=args.games, mcts_depth=args.depth,
                              lr=args.lr, out_path=args.out, save_every=args.save_every,
                              max_replay=args.max_replay, seed=args.seed)
    print(f"[train] done: final avg loss {loss:.4f} -> saved to {args.out}")


if __name__ == "__main__":
    main()

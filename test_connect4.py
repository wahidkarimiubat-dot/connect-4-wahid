"""Engine + MCTS unit tests."""
import numpy as np

from connect4.game import Board, GameError, P1, P2
from connect4.mcts import policy_from_mcts, run_mcts
from connect4.net import ConnectFourNet


def test_moves_gravity_and_undo():
    b = Board()
    b.make_move(3)
    assert b.state[5, 3] == P1 and b.to_move == P2
    b.make_move(6)
    b.make_move(3)
    assert b.state[4, 3] == P1
    assert b.undo() == 3
    assert b.state[4, 3] == 0 and b.to_move == P1


def test_full_column_is_rejected():
    b = Board()
    for _ in range(6):
        b.make_move(0)
    assert 0 not in b.legal_moves()
    try:
        b.make_move(0)
        raise AssertionError("full column must raise GameError")
    except GameError:
        pass


def test_win_detection_and_line():
    b = Board()
    for c in (0, 6, 0, 6, 0, 6):
        b.make_move(c)
    assert b.winner is None
    b.make_move(0)
    assert b.winner == P1
    line = b.winning_line()
    assert line is not None and len(line) >= 4


def test_copy_is_independent():
    b = Board()
    b.make_move(2)
    nb = b.copy()
    nb.make_move(2)
    assert nb.state[4, 2] == P2 and b.state[4, 2] == 0
    assert nb.history == [2, 2] and b.history == [2]


def test_horizontal_flip_matches_mirrored_board():
    import torch
    from connect4.net import encode_board
    b = Board()
    b.make_move(0); b.make_move(1)
    m = Board()
    m.make_move(6); m.make_move(5)
    assert torch.equal(torch.flip(encode_board(b), dims=[2]), encode_board(m))


def test_mcts_returns_legal_move_and_policy():
    net = ConnectFourNet().eval()
    b = Board()
    col, root, elapsed = run_mcts(net, b, num_simulations=12)
    assert col in b.legal_moves()
    assert elapsed >= 0
    pi = policy_from_mcts(root)
    assert pi.shape == (7,)
    assert abs(float(pi.sum()) - 1.0) < 1e-6
    assert np.all(pi >= 0)


def test_heuristic_blocks_immediate_loss():
    from connect4.train import _heuristic_col
    b = Board()
    for c in (1, 5, 2, 6, 3):
        b.make_move(c)
    assert b.to_move == P2
    assert _heuristic_col(b, b.to_move) in (0, 4)


def test_self_play_samples_from_policy():
    from connect4.train import _play_game
    net = ConnectFourNet().eval()
    game = _play_game(net, mcts_depth=2, rng=np.random.default_rng(1))
    assert game
    for _, pi, outcome in game:
        assert pi.shape == (7,) and abs(float(pi.sum()) - 1.0) < 1e-4
        assert outcome in (-1, 0, 1)


def test_mcts_with_root_noise_is_reproducible_with_rng():
    net = ConnectFourNet().eval()
    b = Board()
    c1, _, _ = run_mcts(net, b.copy(), num_simulations=10, root_noise=True,
                        rng=np.random.default_rng(7))
    c2, _, _ = run_mcts(net, b.copy(), num_simulations=10, root_noise=True,
                        rng=np.random.default_rng(7))
    assert c1 == c2
    assert c1 in b.legal_moves()


class _BiasedNet(ConnectFourNet):
    """Always prefers one column so search alone cannot find tactics."""

    def __init__(self, favourite: int):
        super().__init__()
        self.favourite = favourite

    def forward(self, x):
        import torch
        n = x.shape[0]
        moves = torch.full((n, 7), -5.0)
        moves[:, self.favourite] = 5.0
        return moves, torch.full((n,), 0.5)


def _board_from_moves(moves):
    b = Board()
    for col in moves:
        b.make_move(col)
    return b


def test_mcts_takes_immediate_win_despite_biased_prior():
    b = _board_from_moves((0, 4, 1, 5, 2, 6))
    col, root, _ = run_mcts(_BiasedNet(0), b, num_simulations=8)
    assert col == 3
    assert set(root.children) == {3}


def test_mcts_blocks_immediate_loss_despite_biased_prior():
    b = _board_from_moves((2, 4, 0, 3, 4, 5))
    col, root, _ = run_mcts(_BiasedNet(0), b, num_simulations=8)
    assert col == 6
    assert set(root.children) == {6}


def test_trained_mcts_blocks_immediate_loss_at_every_budget():
    from model import get_net
    b = _board_from_moves((2, 4, 0, 3, 4, 5))
    for sims in (40, 160, 600):
        col, _, _ = run_mcts(get_net(), b, num_simulations=sims)
        assert col == 6


def test_trained_mcts_blocks_immediate_loss_in_complex_position():
    from model import get_net
    b = _board_from_moves((1, 2, 4, 1, 2, 2, 5, 4, 0, 5, 5, 2, 2, 0,
                           2, 6, 3, 4, 5, 1, 1, 6))
    col, _, _ = run_mcts(get_net(), b, num_simulations=160)
    assert col == 3

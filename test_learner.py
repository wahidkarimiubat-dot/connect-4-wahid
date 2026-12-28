"""Learner tests: deadlock regression, annotation, fine-tune, gate, buffer."""
import copy

import torch

import learner as L
from connect4.game import Board
from connect4.net import ConnectFourNet


def short_game():
    b = Board()
    for c in (3, 3, 4, 4, 2, 2):
        b.make_move(c)
    return b.history


def test_due_does_not_deadlock():
    ol = L.OnlineLearner(enabled=True)
    ol.new_games = L.MIN_GAMES
    ol.last_trains_at.append(0.0)
    assert ol._due() is True          # used to self-deadlock on nested lock
    assert isinstance(ol.last_cycle_at(), float)


def test_annotate_finetune_eval_and_save(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "MCTS_DEPTH_ANNOTATE", 2)
    ol = L.OnlineLearner(enabled=True)
    games = [{"moves": short_game(), "outcome": "ai", "ai_first": False}]
    net = ConnectFourNet().eval()
    samples = ol._annotate_games(net, games)
    assert samples
    x, pi, v = samples[0]
    assert tuple(x.shape) == (3, 6, 7)
    assert pi.shape == (7,) and abs(float(pi.sum()) - 1.0) < 1e-4
    assert v in (-1.0, 0.0, 1.0)

    before = ol._eval_loss(net, samples)
    cand = copy.deepcopy(net)
    loss = ol._finetune(cand, samples, epochs=1, lr=1e-3)
    assert loss >= 0 and ol._eval_loss(cand, samples) >= 0
    assert before >= 0

    out = tmp_path / "model.pt"
    ol._save(net, str(out))
    assert out.exists()
    state = torch.load(out, map_location="cpu", weights_only=True)
    assert isinstance(state, dict) and state


def test_failed_cycle_keeps_games_buffered(monkeypatch):
    ol = L.OnlineLearner(enabled=True)
    ol.offer([3, 3, 4, 4], "draw", False)
    assert len(ol.buffer) == 1 and ol.new_games == 1

    def boom(games):
        raise RuntimeError("boom")
    monkeypatch.setattr(ol, "_run_cycle", boom)
    ol._train_cycle()
    assert len(ol.buffer) == 1 and ol.new_games == 1
    assert "boom" in (ol.last_cycle_error or "")
    assert ol.training is False


def test_successful_cycle_consumes_only_trained_games(monkeypatch):
    ol = L.OnlineLearner(enabled=True)
    ol.offer([3, 3, 4, 4], "draw", False)
    ol.offer([2, 2, 5, 5], "draw", False)
    consumed = {}

    def fake_run(games):
        consumed["n"] = len(games)
        ol.offer([1, 1, 6, 6], "draw", False)   # arrives during training
    monkeypatch.setattr(ol, "_run_cycle", fake_run)
    ol._train_cycle()
    assert consumed["n"] == 2
    assert len(ol.buffer) == 1
    assert ol.buffer[0]["moves"] == [1, 1, 6, 6]


def test_offer_ignores_short_and_disabled():
    ol = L.OnlineLearner(enabled=True)
    ol.offer([3, 4], "you", False)
    assert ol.buffer == []
    off = L.OnlineLearner(enabled=False)
    off.offer([3, 3, 4, 4], "you", False)
    assert off.buffer == [] and off.new_games == 0


def test_rejected_cycle_keeps_games_and_sets_cooldown(monkeypatch):
    ol = L.OnlineLearner(enabled=True)
    for _ in range(L.MIN_GAMES):
        ol.offer([3, 3, 4, 4], "draw", False)
    monkeypatch.setattr(ol, "_run_cycle", lambda games: False)
    ol._train_cycle()
    assert len(ol.buffer) == L.MIN_GAMES
    assert ol.new_games == L.MIN_GAMES
    assert ol.training is False
    assert ol.last_trains_at
    assert ol._due() is False

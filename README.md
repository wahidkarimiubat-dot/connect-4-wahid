# Connect Four — AI model + web app

An end-to-end Connect Four project:

* **AI model** — a small ResNet that predicts *win probability* and a *move
  distribution*, guided by **Monte Carlo Tree Search**. It is trained by
  MCTS self-play (no hand-written rules).
* **Web app** — a polished, playable game in the browser where you play
  against the model. Difficulty (MCTS depth) is selectable.

Runtime deps are `numpy` + CPU-only `torch` (plus `psycopg` when using
Postgres), see `requirements.txt`. Install with:

```powershell
pip install -r requirements.txt
pip install -r requirements-dev.txt   # pytest, for running the tests
```

## Layout

```
connect4/
  game.py      engine: Board, moves, win detection, gravity checks
  net.py       neural network + board encoding
  mcts.py      MCTS planner (the "AI brain")
  train.py     self-play trainer + CLI (mirror augmentation, root noise)
  evaluate.py  head-to-head agent benchmark (MCTS / greedy / heuristic / random)
  heuristics.py four-heuristic alpha-beta study (H1-H4 + round robin)
  model.pt     trained checkpoint (committed so a deploy starts strong)
web/           index.html / app.js / style.css  (the UI)
server.py      stdlib HTTP server: serves web/ and exposes a JSON API
store.py       sessions, accounts (PBKDF2), SQLite/Postgres persistence
learner.py     online learner (validation-gated fine-tuning)
model.py       checkpoint loader with hot-reload
tests          test_*.py (pytest)
```

## 0. Test

```powershell
pytest -q
```

## 1. Train the model

```powershell
python -m connect4.train --games 120 --depth 12
```

* `--games`  self-play games per round (more = stronger, slower).
* `--depth`  MCTS simulations per move during training (more = better
  targets, slower).

A good CPU setting is `--games 120 --depth 12` (~a few minutes). The
checkpoint is written to `connect4/model.pt`.

## 2. Run the web app

```powershell
python server.py            # default port 8321
python server.py --port 9000
```

Then open **http://127.0.0.1:8321** in a browser.

The server auto-reloads `model.pt` if it is retrained, so you can train a
better model and see it pick up without restarting.

## 3. Multi-user + persistence

The app is **multi-user** — each browser gets its own game via an HttpOnly
`c4` cookie, so many players can play at the same time. Each session has its
own lock, so double-clicks or two tabs can't corrupt a game; login/logout
rotate the cookie token. Finished games are recorded under the account
username (guests are stored under a non-ranked `guest:<name>` key) and a
**leaderboard** (accounts by wins) and **recent-games** list are shown in the
sidebar. Passwords are PBKDF2-HMAC-SHA256 (600k iterations) and login/register
are rate-limited per IP.

* **No database configured** → games live in memory (per session) and a
  local `c4.db` (SQLite) records them. Fully self-contained (`C4_DB_PATH`
  overrides the SQLite path).
* **`DATABASE_URL` set** (Postgres / Neon) → that database is used instead
  of SQLite. Tables are created automatically on first boot.

Neon setup:
1. Create a Neon project, get the **Pooled** connection string.
2. Put it in the app's `DATABASE_URL` env var (Render does this for you —
   see below).
3. Done — `server.py` connects, auto-creates the `games` and `scores`
   tables, and starts persisting.

## 4. Deploy to Render + Neon

1. `git init && git add -A && git commit` → push to a fresh GitHub repo
   (`model.pt` is committed, so the deployed app uses the trained model).
2. In Render: **New → Blueprint** and pick the repo. `render.yaml` creates
   the web service automatically (free plan, CPU torch build step,
   `python server.py`).
3. Set the `DATABASE_URL` env var = your Neon **pooled** connection string
   (the blueprint prompts for it; `sync: false`).
4. Render injects `PORT`; the app binds `0.0.0.0:$PORT`.

> Free-tier Render instances sleep after ~15 min idle, so the first move
> after a sleep takes 20–60 s while Python + torch boot. A paid instance
> stays warm. Render's disk is ephemeral, so online-learner weight updates
> are lost on redeploy/restart (the committed `model.pt` is the baseline).

## 5. Play

Click a column (or press keys **1–7**) to drop your piece. The AI replies.
* **Difficulty** changes how deep the AI thinks (Easy / Medium / Hard); the
  difficulty a game started at is what gets recorded for it.
* **First move** lets you start or let the AI open.
* **Undo** takes back your last move + the AI's reply (disabled while the
  AI is thinking and after the game ends).

## How the AI works

1. **Encoding** — the board becomes three 6×7 planes (P1, P2, "who is to
   move"), each normalized to [-1, 1].
2. **Network** — a 3-conv ResNet trunk feeds two heads: a 7-wide
   *move* head (how good each column looks) and a *value* head
   (probability the to-move side wins).
3. **MCTS** — a fixed number of playouts. Before expanding a node, it checks
   one-move tactics: take an immediate win, or if the opponent can win next
   move, only consider the blocking columns. Each playout then descends with
   PUCT (mean Q + prior bonus), the network evaluates the leaf, and the result
   is backpropagated. Best child = most visits.
4. **Training** — both sides self-play with MCTS (root Dirichlet noise,
   opening temperature 1.0 then sharpened); every position becomes a
   (encoded board, MCTS visit distribution, game outcome) target, mirrored
   horizontally for free extra data. Loss is policy cross-entropy + value
   MSE. More self-play → stronger model.
5. **Evaluation** — `python -m connect4.evaluate --games 20 --sims 40` plays
   MCTS, greedy-net, heuristic and random agents against each other and
   reports wins/losses/draws, so strength changes are measured not assumed.

### Online learner

Finished games are buffered and a background thread periodically annotates
them with MCTS and fine-tunes a copy of the model (plus a little self-play
when human games are sparse). The candidate is promoted only if its loss on
a held-out validation slice does not worsen (within 2%); otherwise it is
rejected. Failed cycles keep the game buffer intact for the next attempt.
Weights are swapped atomically and hot-reloaded by `model.get_net()`.

## Notes / limits

* The trained model beats a random player convincingly and is playable; it
  is *not* a perfect solver. Deeper MCTS at inference time (Hard) plays far
  better than the network alone.
* To make it near-unbeatable, raise training games/depth and/or raise the
  inference MCTS depth.
* MCTS evaluates one leaf at a time on CPU (~0.3 s at Medium, ~1.1 s at Hard
  per move on a typical machine); concurrent games share CPU threads.

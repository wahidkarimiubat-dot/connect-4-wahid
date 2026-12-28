/* Connect Four frontend — talks to the local AI server via JSON. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const boardEl = $("board");
  const ROWS = 6, COLS = 7;

  let state = null;          // last state payload
  let busy = false;
  let epoch = 0;             // bumped on new game; in-flight AI replies go stale
  let name = loadName();
  let user = null;          // signed-in username (null = guest)
  let csrf = "";            // per-session CSRF token from the server

  function loadName() {
    try { return localStorage.getItem("c4name") || ""; } catch { return ""; }
  }

  // ---------------------------------------------------------------- build
  function buildBoard() {
    boardEl.innerHTML = "";
    const cells = [];
    for (let r = 0; r < ROWS; r++) {
      cells.push([]);
      for (let c = 0; c < COLS; c++) {
        const el = document.createElement("div");
        el.className = "cell";
        el.dataset.r = r; el.dataset.c = c;
        el.tabIndex = 0;
        el.setAttribute("role", "gridcell");
        el.setAttribute("aria-label", `row ${r + 1} column ${c + 1}`);
        el.addEventListener("click", () => onColumn(c));
        el.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onColumn(c); }
        });
        const setColHover = (on) => {
          const grid = boardEl._cells;
          if (!grid) return;
          for (let rr = 0; rr < ROWS; rr++) grid[rr][c].classList.toggle("col-hover", on);
        };
        el.addEventListener("pointerenter", (e) => {
          if (e.pointerType !== "touch") setColHover(true);
        });
        el.addEventListener("pointerleave", (e) => {
          if (e.pointerType !== "touch") setColHover(false);
        });
        boardEl.appendChild(el);
        cells[r].push(el);
      }
    }
    boardEl._cells = cells;
  }

  const cells = () => boardEl._cells;

  // ---------------------------------------------------------------- render
  function pieceFor(v, you) { return v === you ? "you" : "ai"; }

  function render(animateLast = false) {
    if (!state) return;
    const b = state.board;
    const winSet = new Set();
    if (b.winner && state.winning_line) {
      for (const [r, c] of state.winning_line) winSet.add(r * COLS + c);
    }
    const canPlay = state.your_turn && !busy;

    let lastCol = -1, lastTop = -1;
    if (animateLast && b.history.length) {
      lastCol = b.history[b.history.length - 1];
      for (let r = 0; r < ROWS; r++) {
        if (b.state[r][lastCol] !== 0) { lastTop = r; break; }
      }
    }

    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const slotEl = cells()[r][c];
        const v = b.state[r][c];
        const isNew = r === lastTop && c === lastCol;
        let p = slotEl.querySelector(".piece");
        if (v === 0) {
          if (p) p.remove();
        } else if (!p) {
          p = document.createElement("div");
          p.className = "piece " + pieceFor(v, state.you);
          if (isNew) {
            // created lifted, .land is added two frames later -> smooth fall
            p.dataset.new = "1";
          } else {
            p.classList.add("land");   // existing pieces settle instantly
          }
          slotEl.appendChild(p);
        }
        if (p) p.classList.toggle("win", winSet.has(r * COLS + c));
        slotEl.classList.toggle("drop-able", canPlay && !b.legal_moves.includes(c));
      }
    }
    requestAnimationFrame(() => requestAnimationFrame(() => {
      for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
        const p = cells()[r][c].querySelector(".piece");
        if (p && p.dataset.new) { p.classList.add("land"); p.dataset.new = ""; }
      }
    }));

    boardEl.classList.toggle("disabled", !canPlay);
    renderStatus();
    const finished = gameOver();
    const totalMoves = state.board.history.length || 0;
    $("undo").disabled = busy || finished || state.ai_turn || totalMoves < 2;
    if (finished) { loadHistory(); loadLeaderboard(); }
  }

  function gameOver() {
    return state.outcome !== null && state.outcome !== undefined;
  }

  function renderStatus() {
    const s = $("status");
    const turn = $("turnLabel"), sub = $("turnSub"), dot = $("turnDot");
    const banner = $("turnBanner"), bannerText = $("bannerText"), frame = $("boardFrame");
    s.classList.remove("win-you", "win-ai");
    banner.dataset.turn = "neutral";
    frame.dataset.turn = "neutral";
    dot.className = "turn-dot";

    if (state.outcome === "you") {
      s.classList.add("win-you");
      banner.dataset.turn = "you"; frame.dataset.turn = "you";
      bannerText.textContent = "You win!";
      turn.textContent = "You win!";
      sub.textContent = "Nice game.";
      dot.className = "turn-dot you";
      $("hint").textContent = "Press “New game” to play again.";
    } else if (state.outcome === "ai") {
      s.classList.add("win-ai");
      banner.dataset.turn = "ai"; frame.dataset.turn = "ai";
      bannerText.textContent = "AI wins";
      turn.textContent = "AI wins";
      sub.textContent = "Better luck next time.";
      dot.className = "turn-dot ai";
      $("hint").textContent = "Press “New game” to play again.";
    } else if (state.outcome === "draw") {
      banner.dataset.turn = "draw"; frame.dataset.turn = "draw";
      bannerText.textContent = "Draw";
      turn.textContent = "Draw";
      sub.textContent = "Board is full.";
      dot.className = "turn-dot draw";
      $("hint").textContent = "Press “New game” to play again.";
    } else if (state.your_turn) {
      banner.dataset.turn = "you"; frame.dataset.turn = "you";
      bannerText.textContent = "Your turn";
      turn.textContent = "Your turn";
      sub.textContent = `Move ${state.board.history.length + 1} — pick a column`;
      dot.className = "turn-dot you pulse";
      $("hint").textContent = "";
    } else {
      banner.dataset.turn = "ai"; frame.dataset.turn = "ai";
      bannerText.textContent = "AI is thinking…";
      turn.textContent = "AI's turn";
      sub.textContent = state.ai_last_ms
        ? `thinking… last move took ${Math.round(state.ai_last_ms)} ms`
        : "thinking…";
      dot.className = "turn-dot ai pulse";
      $("hint").textContent = "";
    }
  }

  // ---------------------------------------------------------------- api
  async function api(path, body) {
    const headers = {};
    if (body) {
      headers["Content-Type"] = "application/json";
      if (csrf) headers["X-CSRF-Token"] = csrf;
    }
    const res = await fetch(path, {
      method: body ? "POST" : "GET",
      headers: body ? headers : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    let data;
    try { data = await res.json(); } catch { data = {}; }
    if (data && typeof data.csrf === "string") csrf = data.csrf;
    if (!res.ok) {
      const err = new Error(data.error || res.statusText);
      err.conflict = !!data.conflict;
      throw err;
    }
    return data;
  }

  async function onColumn(c) {
    if (busy || !state || !state.your_turn || gameOver()) return;
    if (!state.board.legal_moves.includes(c)) return;
    const myEpoch = epoch;
    busy = true;
    let completed = false;
    try {
      // 1) your piece drops now (fast — no waiting on the AI)
      const moved = await api("/api/move", { col: c, name });
      if (myEpoch !== epoch) return;      // a new game started; stale result
      state = moved;
      if (state.ai_turn && !gameOver()) {
        render(true);                     // your piece falls; banner -> "AI is thinking…"
        let replied = null;
        for (let attempt = 0; attempt < 2 && !replied; attempt++) {
          try {
            replied = await api("/api/ai_move", { name });
          } catch (e) {
            if (e.conflict) throw e;
            if (attempt === 0) await new Promise((r) => setTimeout(r, 800));
            else throw e;
          }
        }
        if (myEpoch !== epoch) return;    // new game again; stale reply ignored
        state = replied;
      }
      if (myEpoch === epoch) {
        busy = false;
        completed = true;
        render(true);                     // the AI's piece falls; controls re-enabled
      }
    } catch (e) {
      if (myEpoch === epoch && !e.conflict) flashHint(e.message);
    } finally {
      if (myEpoch === epoch && !completed) {
        busy = false;
        render(false);
      }
    }
  }

  async function requestAiMove() {
    const myEpoch = epoch;
    try {
      state = await api("/api/ai_move", { name });
      if (myEpoch !== epoch) return;
      render(true);
    } catch (e) {
      if (myEpoch === epoch && !e.conflict) flashHint(e.message);
    }
  }

  async function newGame() {
    epoch++;
    const myEpoch = epoch;
    busy = true;
    try {
      const who = document.querySelector("#first button.on")?.dataset.first || "player";
      const diff = document.querySelector("#difficulty button.on")?.dataset.level || "medium";
      const st = await api("/api/reset", { first: who, difficulty: diff, name });
      if (myEpoch !== epoch) return;
      state = st;
      if (!state.your_turn) flashHint("AI is moving…");
      loadLeaderboard();
    } catch (e) {
      if (myEpoch === epoch) flashHint(e.message);
    } finally {
      if (myEpoch === epoch) {
        busy = false;
        if (state) render(false);
      }
    }
  }

  async function undo() {
    if (busy || !state || gameOver() || state.ai_turn) return;
    const myEpoch = epoch;
    busy = true;
    try {
      const st = await api("/api/undo", { name });
      if (myEpoch !== epoch) return;
      state = st;
    } catch (e) {
      if (myEpoch === epoch && e.message !== "nothing to undo") flashHint(e.message);
    } finally {
      if (myEpoch === epoch) {
        busy = false;
        render(false);
      }
    }
  }

  function flashHint(msg) { $("hint").textContent = msg; }

  // --------------------------------------------------------------- auth
  function applyUser(u) {
    user = u;
    if (u) {
      $("loginForm").classList.add("hidden");
      $("guestField").classList.add("hidden");
      $("signedIn").classList.remove("hidden");
      $("signedInName").textContent = u;
      name = u;
      localStorage.setItem("c4user", u);
    } else {
      $("loginForm").classList.remove("hidden");
      $("guestField").classList.remove("hidden");
      $("signedIn").classList.add("hidden");
      name = loadName();
      $("playerName").value = name;
    }
    loadLeaderboard();
  }

  async function doRegister() {
    const u = $("username").value.trim();
    const p = $("password").value;
    const hint = $("authHint");
    hint.textContent = "";
    if (!u) { hint.textContent = "Enter a username."; return; }
    try {
      const r = await api("/api/register", { username: u, password: p });
      applyUser(r.user);
      flashHint("Account created — welcome, " + r.user + "!");
    } catch (e) { hint.textContent = e.message; }
  }

  async function doLogin() {
    const u = $("username").value.trim();
    const p = $("password").value;
    const hint = $("authHint");
    hint.textContent = "";
    try {
      const r = await api("/api/login", { username: u, password: p });
      applyUser(r.user);
      flashHint("Signed in as " + r.user + ".");
    } catch (e) { hint.textContent = e.message; }
  }

  async function doLogout() {
    try { await api("/api/logout", {}); } catch { /* ignore */ }
    applyUser(null);
    api("/api/name", { name }).catch(() => {});
  }

  // --------------------------------------------------------------- misc
  function playerName() {
    const v = $("playerName").value.trim() || "anonymous";
    localStorage.setItem("c4name", v);
    name = v;
    return v;
  }

  async function loadLeaderboard() {
    try {
      const r = await api("/api/leaderboard");
      const lb = $("leaderboard");
      lb.innerHTML = "";
      if (!r.leaderboard.length) {
        lb.innerHTML = '<li class="lb-empty">No games recorded yet.</li>';
        return;
      }
      r.leaderboard.forEach((row, i) => {
        const li = document.createElement("li");
        li.className = "lb-row" + (row.user_id === name ? " me" : "");
        li.innerHTML = `<span class="lb-rank">${i + 1}</span>
          <span class="lb-name">${escapeHtml(row.user_id)}</span>
          <span class="lb-nums">${row.wins}W ${row.losses}L ${row.draws}D</span>`;
        lb.appendChild(li);
      });
    } catch { /* DB may be off; ignore */ }
  }

  async function loadHistory() {
    try {
      const r = await api("/api/history");
      const ul = $("myHistory");
      ul.innerHTML = "";
      const games = r.games || [];
      if (!games.length) {
        ul.innerHTML = '<li class="lb-empty">Play a few games first.</li>';
        return;
      }
      games.forEach((g) => {
        const li = document.createElement("li");
        li.className = "lh-row";
        const label = g.result === "you" ? "W" : g.result === "ai" ? "L" : "D";
        li.innerHTML = `<span class="lh-res ${g.result}">${label}</span>
          <span class="lh-meta">${g.difficulty} · ${g.moves.length} moves ·
          ${Math.round((g.duration_ms || 0) / 1000)}s</span>`;
        li.title = "Moves: " + g.moves.join(", ");
        ul.appendChild(li);
      });
    } catch { /* ignore */ }
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // ---------------------------------------------------------------- wiring
  $("playerName").value = name;
  $("playerName").addEventListener("change", () => {
    playerName();
    api("/api/name", { name }).then(loadLeaderboard).catch(() => {});
  });
  function wireSeg(id, attr) {
    document.querySelectorAll(`#${id} button`).forEach((b) => {
      b.addEventListener("click", () => {
        if (busy) return;
        document.querySelectorAll(`#${id} button`).forEach((x) => {
          const on = x === b;
          x.classList.toggle("on", on);
          x.setAttribute("aria-pressed", on ? "true" : "false");
        });
        if (attr === "difficulty") {
          api("/api/difficulty", { level: b.dataset.level, name })
            .then((r) => flashHint("Now thinking at " + r.difficulty + "."))
            .catch(() => {});
        }
      });
    });
  }
  wireSeg("difficulty", "difficulty");
  wireSeg("first", "first");
  $("newGame").addEventListener("click", newGame);
  $("undo").addEventListener("click", undo);
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    if (e.key >= "1" && e.key <= "7") onColumn(Number(e.key) - 1);
  });

  // model + learner badge
  fetch("/api/about").then((r) => r.json()).then((a) => {
    const badge = $("modelBadge");
    const t = $("modelText");
    if (a.model_trained) {
      badge.classList.add("trained");
      t.textContent = "trained NN + MCTS";
    } else {
      t.textContent = "untrained NN + MCTS";
    }
    if (a.learner) {
      const l = a.learner;
      if (l.enabled) t.textContent += l.training ? " · learning…" : ` · learns online (${l.trains}x)`;
    }
    if (a.db && a.db !== "none") {
      t.textContent += " · " + (a.db === "postgres" ? "Neon" : "sqlite");
    }
  }).catch(() => { $("modelText").textContent = "AI offline"; });

  // restore a signed-in session, if the server remembers it
  api("/api/me").then((r) => {
    if (r.signed_in) {
      applyUser(r.user);
      $("playerName").value = "";
      $("username").value = r.user;
    }
  }).catch(() => {});

  // auth wiring
  $("signIn").addEventListener("click", doLogin);
  $("register").addEventListener("click", doRegister);
  $("signOut").addEventListener("click", doLogout);
  [$("username"), $("password")].forEach((el) =>
    el.addEventListener("keydown", (e) => { if (e.key === "Enter") doLogin(); }));

  // boot
  buildBoard();
  api("/api/state").then((s) => {
    state = s;
    render(false);
    if (s.ai_turn && !gameOver()) requestAiMove();  // a pending AI reply after a reload
  }).catch((e) => flashHint(e.message)).finally(() => {
    loadLeaderboard();
    loadHistory();
  });
})();

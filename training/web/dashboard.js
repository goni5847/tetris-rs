"use strict";
// Draws data.js (written by training/plot.py) with uPlot. Re-reads it every 15 s; charts keep their zoom between refreshes.
const REAL = "#e5484d", GREY = "#9aa3b2", GOLD = "#c79a0b", MUTED = "#667085", GRID = "#e4e7ec";
const COLORS = ["#2f7de1", "#f08c1a", "#1f9d63", "#e5484d", "#7c5cd6", "#c79a0b", "#6b7686", "#0f8b8d", "#b0488f", "#8a5a2b"];
const REF_COLORS = ["#2f7de1", "#7c5cd6", "#0f8b8d"];
const ROTATIONS = ["rotation 0 (as spawned)", "rotation 1 (clockwise)", "rotation 2 (upside down)", "rotation 3 (counter-clockwise)"];
const COLUMNS = Array.from({ length: 10 }, (_, c) => "column " + c);
// piece colours (I O T S Z J L); index 0 empty
const BOARD = ["#f2f4f7", "#2fb5d6", "#f2c230", "#9b5de5", "#3ab56b", "#e5484d", "#3b6fe0", "#f08c1a"];
const dpr = () => window.devicePixelRatio || 1;
const $ = (id) => document.getElementById(id);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const fmt = (v, d = 2) => (v == null ? "-" : (+v).toFixed(d));
const kfmt = (v) => (v >= 1000 ? +(v / 1000).toFixed(1) + "k" : v);

let main = null, D = null, charts = [], layoutKey = "", selected = null, zoomed = new Set();

// ---------------------------------------------------------------- chart helpers
const sync = uPlot.sync("tetris");

function baseSeries() { return { label: "step", value: (u, v) => (v == null ? "" : v.toLocaleString()) }; }

function line(label, stroke, extra = {}) {
  return { label, stroke, width: 2, points: { show: false }, spanGaps: true, value: (u, v) => fmt(v), ...extra };
}

function axes(opts) {
  const common = { stroke: MUTED, grid: { stroke: GRID, width: 1 }, ticks: { show: false }, font: "13px system-ui", size: 52 };
  return [{ ...common, size: 34, values: (u, v) => v.map(kfmt) },
    { ...common, values: opts.yFmt || ((u, v) => v.map((x) => +x.toPrecision(3))), ...(opts.ySplits ? { splits: opts.ySplits } : {}) }];
}

// shaded exploration phase, drawn behind the lines
function exploreHook(u) {
  if (!D.explore_end) return;
  const { left, top, width, height } = u.bbox, x1 = Math.max(left, u.valToPos(0, "x", true)), x2 = Math.min(left + width, u.valToPos(D.explore_end, "x", true));
  if (x2 <= x1) return;
  u.ctx.save(); u.ctx.fillStyle = "rgba(102,112,133,0.09)"; u.ctx.fillRect(x1, top, x2 - x1, height); u.ctx.restore();
}

// error bars (±1 standard error) and the gold star of the best model, for the greedy series `si`
// `prefix` "ema_" draws the smoothed weights' series in blue; only the live series ("") gets the rings and, if it is the chosen kind, the star
function greedyHook(si, key, prefix = "", color = REAL) {
  return (u) => {
    const g = D.g, sem = g[prefix + key + "_sem"], ctx = u.ctx, r = dpr(), vals = g[prefix + key];
    if (!vals) return;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.3 * r;
    g.step.forEach((s, i) => {
      const v = vals[i], e = sem && sem[i];
      if (v == null || e == null) return;
      const x = u.valToPos(s, "x", true), y1 = u.valToPos(v - e, "y", true), y2 = u.valToPos(v + e, "y", true), c = 4 * r;
      ctx.beginPath(); ctx.moveTo(x, y1); ctx.lineTo(x, y2); ctx.moveTo(x - c, y1); ctx.lineTo(x + c, y1); ctx.moveTo(x - c, y2); ctx.lineTo(x + c, y2); ctx.stroke();
    });
    ctx.restore();
    if (prefix === "" && key === "ppg" && D.tied) {  // hollow gold ring: this test cannot be told apart from the best one
      ctx.save(); ctx.strokeStyle = GOLD; ctx.lineWidth = 2 * r;
      g.step.forEach((s, i) => { if (D.tied[i] && g[key][i] != null) { ctx.beginPath(); ctx.arc(u.valToPos(s, "x", true), u.valToPos(g[key][i], "y", true), 9 * r, 0, 2 * Math.PI); ctx.stroke(); } });
      ctx.restore();
    }
    const b = D.best_kind === (prefix ? "ema" : "live") ? g.step.indexOf(D.best_step) : -1;
    if (b >= 0 && vals[b] != null) {
      ctx.save(); ctx.font = `${26 * r}px system-ui`; ctx.fillStyle = GOLD; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 3 * r; const x = u.valToPos(g.step[b], "x", true), y = u.valToPos(vals[b], "y", true);
      ctx.strokeText("★", x, y); ctx.fillText("★", x, y); ctx.restore();
    }
  };
}

// one chart: tables = [[x, y, y…], …] joined on x; series config for every y, in order
function addChart(parent, title, note, spec) {
  const panel = el("div", "panel"); panel.appendChild(el("h3", "", title));
  const box = el("div", "chart"); panel.appendChild(box);
  if (note) panel.appendChild(el("div", "note", note));
  parent.appendChild(panel);
  const chart = { box, spec, u: null };
  charts.push(chart);
  return chart;
}

function build(chart) {
  const { data, series, opts = {}, hooks = {} } = chart.spec(D);
  chart.data = data;
  const w = chart.box.clientWidth || 400;
  const o = {
    width: w, height: 270, series: [baseSeries(), ...series], axes: axes(opts),
    scales: { x: { time: false }, y: opts.y || { range: (u, lo, hi) => [0, hi * 1.1 || 1] } },
    cursor: { sync: { key: sync.key }, drag: { x: true, y: false }, points: { size: 7 } },
    legend: { live: opts.live !== false },
    hooks: {
      drawClear: [exploreHook, ...(hooks.drawClear || [])], draw: hooks.draw || [],
      setSelect: [(u) => { if (u.select.width > 0) zoomed.add(chart); }],  // only a drag by the user is a zoom; new data also moves the axis
    },
    bands: opts.bands,
  };
  chart.u = new uPlot(o, data, chart.box);
  zoomed.delete(chart);
  chart.u.over.addEventListener("click", () => selectNearest(chart.u));
  chart.u.over.addEventListener("dblclick", () => { chart.u.setData(chart.data, true); zoomed.delete(chart); });
}

function update(chart) {
  const { data } = chart.spec(D);
  chart.data = data;
  if (zoomed.has(chart)) { const s = chart.u.scales.x, [a, b] = [s.min, s.max]; chart.u.setData(data, false); chart.u.setScale("x", { min: a, max: b }); }
  else chart.u.setData(data, true);
}

// ---------------------------------------------------------------- specs
const join = (tables) => uPlot.join(tables);

function modelSpec(key, label) {
  return (D) => {
    const tables = [], series = [];
    D.others.forEach((o, i) => { tables.push([o.step, o[key]]); series.push(line(o.name, REF_COLORS[i % 3] + "aa", { width: 1.4 })); });
    tables.push([D.log.step, D.log[key]]); series.push(line("training log", GREY, { width: 2 }));
    tables.push([D.g.step, D.g[key]]); series.push(line("greedy test (live weights)", REAL, { width: 2.2, points: { show: true, size: 8, fill: REAL, stroke: REAL } }));
    const gi = series.length, draws = [(u) => greedyHook(gi, key)(u)];
    const ema = D.g["ema_" + key];
    if (ema && ema.some((v) => v != null)) {  // the smoothed copy of the weights, tested at the same moments
      tables.push([D.g.step, ema]); series.push(line("greedy test (smoothed weights, ema)", COLORS[0], { width: 2.2, points: { show: true, size: 7, fill: COLORS[0], stroke: COLORS[0] } }));
      const ei = series.length; draws.push((u) => greedyHook(ei, key, "ema_", COLORS[0])(u));
    }
    return { data: join(tables), series, hooks: { draw: draws } };
  };
}

// share of placements per rotation / per leftmost column: stacked areas, every series is the running total, drawn from the top one
// down so the lower ones show on top of it; `rows[i][test]` is the percent of series i in that test
function stackedSpec(key, labels) {
  return (D) => {
    const raw = D.g[key], step = D.g.step, cum = [];
    let acc = new Array(step.length).fill(0);
    raw.forEach((row) => { acc = acc.map((v, i) => v + (row[i] || 0)); cum.push(acc); });
    const order = raw.map((_, i) => i).reverse();
    const series = order.map((i) => ({
      label: labels[i], stroke: COLORS[i], fill: COLORS[i] + "e6", width: 0, points: { show: false },
      value: (u, v, si, idx) => (idx == null || raw[i][idx] == null ? "-" : fmt(raw[i][idx], 1) + " %"),
    }));
    return { data: [step, ...order.map((i) => cum[i])], series, opts: { y: { range: () => [0, 100] } } };
  };
}

function speedSpec(D) {
  return { data: [D.g.step, D.g.fpl_median, D.g.fpl_mean],
    series: [line("median placement", REAL, { points: { show: true, size: 7, fill: REAL, stroke: REAL } }), line("mean", COLORS[1], { dash: [6, 4], points: { show: true, size: 6, fill: COLORS[1], stroke: COLORS[1] } })] };
}

function surfaceSpec(D) {
  const pts = { points: { show: true, size: 7 } };
  return { data: [D.g.step, D.g.end_holes, D.g.end_height, D.g.end_bumpiness], series: [line("holes", COLORS[2], pts), line("total height", COLORS[3], pts), line("bumpiness", COLORS[4], pts)] };
}

const totalSpec = (D) => ({ data: [D.log.step, D.log.total], series: [line("sum of all terms", COLORS[2])], opts: { y: { range: (u, lo, hi) => [Math.min(lo, 0), Math.max(hi, 0) + 1] } } });
// reward terms differ a lot in size (a line clear is worth far more than a hole costs): shown on an asinh scale (linear near 0,
// compressed far from it), labels in real values; the range and the ticks follow the data
const ASINH = 5, asinh = (v) => (v == null ? null : Math.asinh(v / ASINH)), unasinh = (v) => ASINH * Math.sinh(v);
const TICKS = [-1000, -300, -100, -30, -10, -3, 0, 3, 10, 30, 100, 300, 1000];
const termsSpec = (D) => {
  const names = Object.keys(D.log.terms), data = names.map((n) => D.log.terms[n].map(asinh));
  const all = data.flat().filter((v) => v != null), lo = Math.min(0, ...all) - 0.3, hi = Math.max(0, ...all) + 0.3;
  return { data: [D.log.step, ...data],
    series: names.map((n, i) => line(n, COLORS[i % 10], { width: 1.8, value: (u, v) => (v == null ? "-" : fmt(unasinh(v), 1)) })),
    opts: { live: false, y: { range: () => [lo, hi] }, ySplits: () => TICKS.map(asinh).filter((v) => v >= lo && v <= hi), yFmt: (u, sp) => sp.map((v) => +unasinh(v).toFixed(0)) } };
};
const qSpec = (D) => ({ data: [D.log.step, D.log.q], series: [line("max Q", COLORS[0])], opts: { y: { range: (u, lo, hi) => [Math.min(lo, 0), hi * 1.1 + 0.01] } } });
const lossSpec = (D) => ({ data: [D.log.step, D.log.loss, D.log.td], series: [line("loss", COLORS[3]), line("TD error", COLORS[1])] });

// ---------------------------------------------------------------- boards
function drawBoard(canvas, b, markHoles) {
  const cell = 16, rows = b.board.length, cols = b.board[0].length;
  canvas.width = cols * cell; canvas.height = rows * cell;
  const ctx = canvas.getContext("2d"); ctx.fillStyle = BOARD[0]; ctx.fillRect(0, 0, canvas.width, canvas.height);
  const filled = (r, c) => b.board[r][c] > 0, seen = new Array(cols).fill(false);
  let holes = 0;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    let v = b.board[r][c];
    if (v > 0) seen[c] = true;
    else if (seen[c]) { holes++; if (markHoles) { ctx.strokeStyle = REAL; ctx.lineWidth = 2; ctx.strokeRect(c * cell + 2, r * cell + 2, cell - 5, cell - 5); } }  // a hole stays empty, outlined in red
    if (v > 0) { ctx.fillStyle = BOARD[v]; ctx.fillRect(c * cell, r * cell, cell - 1, cell - 1); }
  }
  return holes;
}

function figure(b, caption, cls, markHoles, onclick) {
  const f = el("figure", cls || ""), cap = el("figcaption"), cv = document.createElement("canvas");
  const holes = drawBoard(cv, b, markHoles);
  cap.textContent = `${caption}${b.score != null ? " · score " + b.score : ""}${markHoles ? " · " + holes + " holes" : ""}`;
  f.append(cap, cv); if (onclick) f.onclick = onclick;
  return f;
}

function renderBoards() {
  const strip = $("strip"), sel = $("selected");
  strip.innerHTML = ""; sel.innerHTML = "";
  const greedy = D.boards.kind === "greedy";
  D.boards.items.forEach((b) => {
    const best = greedy && b.step === D.best_step;
    const f = figure(b, `${best ? "★ " : ""}${kfmt(b.step)}`, selected === b.step ? "sel" : "", greedy, greedy ? () => { selected = b.step; renderBoards(); } : null);
    if (best) f.querySelector("figcaption").className = "best";
    strip.appendChild(f);
  });
  const tests = D.boards.tests, steps = Object.keys(tests).map(Number);
  if (greedy && steps.length) {
    const step = steps.includes(selected) ? selected : (steps.includes(D.best_step) ? D.best_step : steps[steps.length - 1]);
    $("selected-title").innerHTML = `Games of the test at step ${step.toLocaleString()} <small>(the last ${tests[step].length} that ended; click any chart or board to pick another test)</small>`;
    tests[step].forEach((b, i) => sel.appendChild(figure(b, `game ${i + 1}`, "", true)));
  }
}

function selectNearest(u) {
  if (u.cursor.idx == null || !D.g.step.length) return;
  const x = u.data[0][u.cursor.idx];
  let best = D.g.step[0];
  D.g.step.forEach((s) => { if (Math.abs(s - x) < Math.abs(best - x)) best = s; });
  selected = best; renderBoards();
}

// ---------------------------------------------------------------- page
function section(parent, text, cls, aside) {
  parent.appendChild(el("h2", cls, `<span>${text}</span><small>${aside || ""}</small>`));
}

// the final re-test: every candidate on the same fresh boards, with standard errors
function rankTable() {
  const R = D.rank, top = R.candidates.find((c) => c.chosen);
  section(main, "FINAL RE-TEST: which checkpoint is really the best?", "real", `fresh boards (seed ${R.seed}) that training never used · at least ${R.min_games.toLocaleString()} games each · the same boards for every candidate`);
  const rows = R.candidates.slice().sort((a, b) => b.ppg - a.ppg).map((c) => {
    const note = c.chosen ? "★ chosen" : c.tied ? "tied with the best" : "behind";
    return `<tr class="${c.chosen ? "win" : ""}"><td>${c.step.toLocaleString()}</td><td>${c.kind === "ema" ? "smoothed (ema)" : "live"}</td><td>${fmt(c.ppg, 0)} ± ${fmt(c.ppg_sem, 0)}</td><td>${c.games.toLocaleString()}</td><td>${fmt(c.lines_per_game, 1)}</td>` +
      `<td>${c.training_ppg == null ? "-" : fmt(c.training_ppg, 0)}</td><td>${note}</td></tr>`;
  }).join("");
  const t = el("table", "rank", `<thead><tr><th>step</th><th>weights</th><th>pieces per game ± std. error</th><th>games</th><th>lines per game</th><th>in its training test</th><th></th></tr></thead><tbody>${rows}</tbody>`);
  main.appendChild(t);
  main.appendChild(el("p", "note", `A difference under 2 standard errors of the difference is noise. "In its training test" is what the same model scored there (a maximum of noisy tests tends to be too high).`));
}

function layout() {
  main = $("main"); main.innerHTML = ""; charts.forEach((c) => c.u && c.u.destroy()); charts = []; zoomed.clear();
  const row = (cls) => { const r = el("div", "row " + (cls || "")); main.appendChild(r); return r; };
  const tested = D.g.step.length > 0;

  section(main, "THE MODEL: greedy test, no random actions", "real", "what make eval / watch play · bars ±1 std. error · ★ best model · grey area: exploring · drag to zoom, double-click to reset");
  let r = row();
  [["ppg", "Pieces per game (survival)", "the number that picks the best model · ring = cannot be told apart from the best · blue = smoothed weights (ema)"], ["lpg", "Lines cleared per game"], ["score", "Score per game"], ["rate", "Lines per 1000 pieces", "near its maximum of 400 for a strong model: no longer tells models apart"]]
    .forEach(([k, t, note]) => addChart(r, t, note || "", modelSpec(k)));
  if (D.rank) rankTable();

  if (tested) {
    section(main, "WHAT THE MODEL DOES", "real", "greedy tests: where it puts the pieces, how long that takes, how its boards look at game over");
    r = row();
    addChart(r, "Rotation chosen", "share of placements, stacked; hover for each", stackedSpec("rot", ROTATIONS));
    addChart(r, "Column chosen (leftmost cell of the piece)", "share of placements, stacked; hover for each", stackedSpec("col", COLUMNS));
    r = row();
    addChart(r, "Speed: frames per placement", "1 = drops at once; every turn and sidestep costs a frame while gravity pulls", speedSpec);
    addChart(r, "Board at game over", "", surfaceSpec);
  }

  section(main, "THE MODEL'S BOARDS AT GAME OVER", D.boards.kind === "greedy" ? "real" : "train", D.boards.kind === "greedy" ? "oldest left · holes in red · ★ best model · click one to see that test's games" : "from the training log: no greedy test has run yet");
  main.appendChild(el("div", "boards", "")).id = "strip";
  const st = el("h2", "real"); st.id = "selected-title"; main.appendChild(st);
  const big = el("div", "boards big"); big.id = "selected"; main.appendChild(big);

  section(main, "WHILE TRAINING", "train", "exploring, weights changing: looks better than the model is · reward per 1000 pieces");
  r = row("four");
  addChart(r, "Total reward", "", totalSpec);
  addChart(r, "Reward by term", "", termsSpec);
  if (D.log.q) addChart(r, "Mean max Q-value", "runaway growth = unstable", qSpec);
  if (D.log.loss) addChart(r, "Loss and TD error", "", lossSpec);
  charts.forEach(build);
}

function render(data) {
  D = data;
  $("best").textContent = D.head.best || ""; $("latest").textContent = D.head.latest || ""; $("info").textContent = D.head.info || "";
  const st = $("status"); st.textContent = D.head.status ? "● " + D.head.status.text : ""; st.style.color = D.head.status ? D.head.status.color : MUTED;
  const key = [!!D.rank, D.g.ema_ppg.some((v) => v != null), D.g.step.length > 0, D.others.map((o) => o.name).join(), D.boards.kind, !!D.log.q, !!D.log.loss, Object.keys(D.log.terms).join()].join("|");
  if (key !== layoutKey) { layoutKey = key; layout(); } else charts.forEach(update);
  renderBoards();
  $("footer").textContent = `data from ${D.generated} · refreshes every 15 s`;
}

function load() {
  const s = document.createElement("script"); s.src = "data.js?t=" + Date.now();
  s.onload = () => { s.remove(); if (window.TETRIS_DATA) render(window.TETRIS_DATA); };
  s.onerror = () => s.remove();
  document.head.appendChild(s);
}
new ResizeObserver(() => charts.forEach((c) => c.u && c.u.setSize({ width: c.box.clientWidth, height: 270 }))).observe(document.body);
load(); setInterval(load, 15000);

/* Operational-view prototype: radar scope, radio feed, speech recognition, semantic belief model,
   trajectory model. Data in ops_data.js (window.OPS), written by export_ops.py. */
{
const D = window.OPS;
const COL = ["#2bc4b0", "#e2607f", "#e0b040", "#b48edb", "#d98c5f"];
const NM = 1.852, FT = 3.28084, LEADS = [10, 20, 30];          // indices of +20, +40, +60 s in 2 s tracks
const $ = (i) => document.getElementById(i);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
// pipeline timing, in seconds of wall time while the scene clock waits
const PH = {radio: 0, asr: 3.2, sbm: 6.0, ctp: 9.0, show: 12.5};

let S = {speed: 1};
const cv = $("scope"), cx = cv.getContext("2d");
const V = {cx: 0, cy: 0, s: 1, W: 1, H: 1, bx: [0, 1, 0, 1]};

function acPos(a, u) {
  const h = a.hist;
  if (u <= 0) {
    const x = (u + 30) / 2, j = Math.max(0, Math.min(h.length - 2, Math.floor(x))), f = Math.max(0, Math.min(1, x - j));
    return [h[j][0] + f * (h[j + 1][0] - h[j][0]), h[j][1] + f * (h[j + 1][1] - h[j][1]), h[j][2] + f * (h[j + 1][2] - h[j][2])];
  }
  const p0 = h[h.length - 1], fl = a.flown, x = Math.min(u, 60) / 2, j = Math.min(fl.length - 2, Math.floor(x)), f = Math.min(1, x - j);
  const g = (d) => fl[j][d] + f * (fl[j + 1][d] - fl[j][d]);
  return [p0[0] + g(0) / 1000, p0[1] + g(1) / 1000, a.alt + g(2) * FT];
}
function quant(a, q) { const b = [...a].sort((u, v) => u - v); return b[Math.min(b.length - 1, Math.floor(q * b.length))]; }

// density regions: kernel density on a grid, holding 50 % (dark) and 90 % (light) of the forecast
function region(P) {
  const n = P.length, mx = P.reduce((s, p) => s + p[0], 0) / n, my = P.reduce((s, p) => s + p[1], 0) / n;
  const sx = Math.sqrt(P.reduce((s, p) => s + (p[0] - mx) ** 2, 0) / n), sy = Math.sqrt(P.reduce((s, p) => s + (p[1] - my) ** 2, 0) / n);
  const hx = Math.max(0.12, 1.06 * sx * n ** -0.2), hy = Math.max(0.12, 1.06 * sy * n ** -0.2);
  const f = (x, y) => P.reduce((s, p) => s + Math.exp(-0.5 * (((x - p[0]) / hx) ** 2 + ((y - p[1]) / hy) ** 2)), 0);
  const fp = P.map((p) => f(p[0], p[1])), t50 = quant(fp, 0.5), t90 = quant(fp, 0.1);
  const G = 72, x0 = Math.min(...P.map((p) => p[0])) - 3 * hx, x1 = Math.max(...P.map((p) => p[0])) + 3 * hx;
  const y0 = Math.min(...P.map((p) => p[1])) - 3 * hy, y1 = Math.max(...P.map((p) => p[1])) + 3 * hy;
  const oc = document.createElement("canvas"); oc.width = oc.height = G;
  const o = oc.getContext("2d"), img = o.createImageData(G, G);
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
    const v = f(x0 + (i + 0.5) / G * (x1 - x0), y1 - (j + 0.5) / G * (y1 - y0)), k = 4 * (j * G + i);
    const a = v >= t50 ? 0.42 : v >= t90 ? 0.18 : 0;
    img.data[k] = 220; img.data[k + 1] = 235; img.data[k + 2] = 245; img.data[k + 3] = a * 255;
  }
  o.putImageData(img, 0, 0);
  return {oc, x0, x1, y0, y1, inside: (x, y) => f(x, y) >= t90};
}
function prepare(sc, tx) {
  const r = tx.result, a = sc.aircraft.find((q) => q.cs === r.aircraft), p0 = a.hist[a.hist.length - 1];
  tx.ac = a;
  tx.abs = r.tracks.map((tr) => tr.map((p) => [p0[0] + p[0] / 1000, p0[1] + p[1] / 1000]));
  tx.regions = LEADS.map((L) => region(tx.abs.map((t) => t[L])));
  tx.check = LEADS.map((L, j) => { const f = a.flown[L]; return tx.regions[j].inside(p0[0] + f[0] / 1000, p0[1] + f[1] / 1000); });
}
D.forEach((sc) => sc.transmissions.forEach((t) => t.featured && prepare(sc, t)));

function load(k) {
  const sc = D[k], feat = sc.transmissions.filter((t) => t.featured), ts = sc.aircraft.map((a) => a.t);
  S = {k, sc, feat, i: 0, tmin: Math.max(Math.min(...ts) - 30, feat[0].t - 10),
       tmax: Math.min(Math.max(...ts) + 60, feat[feat.length - 1].t + 62),
       phase: "fly", pt: 0, cur: null, shown: null, minor: null, minorT: 0, playing: true, speed: S.speed || 1};
  S.T = S.tmin; S.done = new Set();
  fit();
  document.querySelectorAll("#scenes button").forEach((b, j) => b.setAttribute("aria-pressed", String(j === k)));
  $("play").textContent = "Pause";
  marks(); resetSide();
}
function fit() {
  const xs = [], ys = [];
  for (const a of S.sc.aircraft) for (let T = S.tmin; T <= S.tmax; T += 4) { const u = T - a.t; if (u > 60) continue; const p = acPos(a, u); xs.push(p[0]); ys.push(p[1]); }
  for (const t of S.feat) for (const tr of t.abs) { xs.push(tr[30][0]); ys.push(tr[30][1]); }
  V.bx = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  resize();
}
function resize() {
  const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  cv.width = r.width * dpr; cv.height = r.height * dpr; cx.setTransform(dpr, 0, 0, dpr, 0, 0);
  V.W = r.width; V.H = r.height;
  const [x0, x1, y0, y1] = V.bx, pad = 80;
  V.s = Math.min((V.W - 2 * pad) / (x1 - x0 || 1), (V.H - 2 * pad) / (y1 - y0 || 1));
  V.cx = (x0 + x1) / 2; V.cy = (y0 + y1) / 2;
}
const X = (x) => V.W / 2 + (x - V.cx) * V.s, Y = (y) => V.H / 2 - (y - V.cy) * V.s;
function path(c, P) { c.beginPath(); P.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.stroke(); }

// ---------- the scene clock and the pipeline
function step(dt) {
  if (S.minor) S.minorT += dt;
  if (!S.playing) return;
  if (S.phase === "fly") {
    const next = S.feat[S.i];
    S.T += dt * S.speed;
    for (const t of S.sc.transmissions) if (!t.featured && !S.done.has(t) && S.T >= t.t) { S.done.add(t); S.minor = t; S.minorT = 0; }
    if (next && S.T >= next.t) { S.T = next.t; S.phase = "read"; S.pt = 0; S.cur = next; S.minor = null; startSide(next); }
    if (S.T >= S.tmax) { S.T = S.tmax; S.playing = false; $("play").textContent = "Play"; }
  } else {
    S.pt += dt;
    sideAt(S.cur, S.pt);
    if (S.pt >= PH.show) { S.shown = S.cur; S.cur = null; S.phase = "fly"; S.i++; }
  }
}

// ---------- side panel
const STEPS = ["s1", "s2", "s3", "s4"];
function resetSide() {
  STEPS.forEach((s) => $(s).classList.remove("on"));
  $("said").innerHTML = "<em>Listening to the frequency…</em>"; $("words").innerHTML = ""; $("asrnote").textContent = "";
  $("who").innerHTML = ""; $("what").innerHTML = ""; $("draws").textContent = ""; $("sbmnote").textContent = ""; $("ctpnote").textContent = "";
  clearCtp();
}
function startSide(tx) {
  resetSide();
  const r = tx.result, said = tx.said.replace(/,/g, "").split(" "), match = align(tx.words.map((w) => w.w), said);
  $("words").innerHTML = tx.words.map((w, i) => {
    const ok = match[i];
    return `<b class="${ok ? "" : "diff"}"${ok ? ` style="border-bottom-color:rgba(147,165,179,${((1 - w.c) * 0.9).toFixed(2)})"` : ""}>${esc(w.w)}</b>`;
  }).join("");
  const heardCs = tx.words.length && tx.words[0].w === said[0];
  const diff = match.some((m) => !m);
  $("asrnote").textContent = [!heardCs ? "The callsign was not heard." : "", diff ? "Orange: words that differ from what was said." : ""].filter(Boolean).join(" ");
  const top = r.recipients.slice(0, 3);
  $("who").innerHTML = top.map((c, j) => `<div class="row"><span>${esc(c.cs)}</span><i><u style="background:${j ? "#5d7a8c" : "var(--sel)"}" data-w="${c.p * 100}"></u></i><s>${Math.round(c.p * 100)} %</s></div>`).join("");
  $("draws").textContent = "· 12 sampled readings";
  $("what").innerHTML = r.readings.map((x, j) => `<div class="row"><span><span class="sw" style="background:${COL[j]}"></span>${esc(x.text)}</span><i><u style="background:${COL[j]}" data-w="${x.n / 12 * 100}"></u></i><s>${x.n} / 12</s></div>`).join("");
  const split = r.readings.length > 1 && r.readings[0].n <= 8;
  $("sbmnote").textContent = r.recipients[0].p < 0.6 ? `Unsure who was addressed: ${top.map((c) => c.cs + " " + Math.round(c.p * 100) + " %").join(", ")}.` :
    split ? "The readings split: both futures stay in the forecast." : "";
  $("ctpnote").textContent = "Each future is the current motion plus a weighted sum of 18 motion components learned from recorded flights.";
}
// heard words that line up with what was said (longest common subsequence)
function align(h, s) {
  const L = h.map(() => new Array(s.length + 1).fill(0)).concat([new Array(s.length + 1).fill(0)]);
  for (let i = h.length - 1; i >= 0; i--) for (let j = s.length - 1; j >= 0; j--)
    L[i][j] = h[i] === s[j] ? 1 + L[i + 1][j + 1] : Math.max(L[i + 1][j], L[i][j + 1]);
  const ok = h.map(() => false);
  for (let i = 0, j = 0; i < h.length && j < s.length;) {
    if (h[i] === s[j]) { ok[i] = true; i++; j++; } else if (L[i + 1][j] >= L[i][j + 1]) i++; else j++;
  }
  return ok;
}
function sideAt(tx, t) {
  STEPS.forEach((s, j) => $(s).classList.toggle("on", t >= [PH.radio, PH.asr, PH.sbm, PH.ctp][j]));
  const w = tx.said.split(" "), n = Math.min(w.length, Math.floor(t / (PH.asr - 0.4) * w.length) + 1);
  $("said").innerHTML = `<em>Controller:</em> “${esc(w.slice(0, n).join(" "))}${n < w.length ? "…" : ""}”`;
  const chips = $("words").children, m = Math.floor((t - PH.asr) / (PH.sbm - PH.asr - 0.3) * chips.length);
  for (let j = 0; j < chips.length; j++) chips[j].classList.toggle("in", j < m || t >= PH.sbm);
  if (t >= PH.sbm) document.querySelectorAll("#who u, #what u").forEach((u) => (u.style.width = u.dataset.w + "%"));
  if (t >= PH.ctp) drawCtp(tx.result, Math.min(1, (t - PH.ctp) / (PH.show - PH.ctp - 0.6)));
}

// ---------- trajectory-model panel: each reading's forecast rebuilt from motion components
const cc = $("ctp"), c2 = cc.getContext("2d");
function clearCtp() { const r = cc.getBoundingClientRect(), d = devicePixelRatio || 1; cc.width = r.width * d; cc.height = r.height * d; c2.setTransform(d, 0, 0, d, 0, 0); c2.clearRect(0, 0, r.width, r.height); }
function drawCtp(r, f) {
  clearCtp();
  const W = cc.clientWidth, H = cc.clientHeight, B = r.builds;
  const all = B.flatMap((b) => b.flatMap((s) => s.xy));
  const xs = all.map((p) => p[1]), ys = all.map((p) => p[0]);        // right of track across, along track up
  const x0 = Math.min(...xs, -800), x1 = Math.max(...xs, 800), y0 = Math.min(...ys, 0), y1 = Math.max(...ys);
  const s = Math.min((W - 24) / (x1 - x0), (H - 36) / (y1 - y0));
  const px = (p) => [W / 2 + (p[1] - (x0 + x1) / 2) * s, H - 10 - (p[0] - y0) * s];
  const nst = B[0].length, pos = f * (nst - 1), k = Math.min(nst - 1, Math.floor(pos)), g = pos - k;
  c2.lineWidth = 1; c2.setLineDash([4, 4]); c2.strokeStyle = "#5d6f7d";
  path(c2, B[0][0].xy.map(px)); c2.setLineDash([]);
  B.forEach((b, j) => {
    const a = b[k].xy, c = b[Math.min(k + 1, nst - 1)].xy;
    c2.strokeStyle = COL[j]; c2.lineWidth = 2.2;
    path(c2, a.map((p, i) => px([p[0] + g * (c[i][0] - p[0]), p[1] + g * (c[i][1] - p[1])])));
  });
  c2.fillStyle = "#93a5b3"; c2.font = "12px Inter";
  c2.fillText(f < 1 ? B[0][Math.min(k + 1, nst - 1)].label : "all 18 components added", 8, 16);
  c2.fillStyle = "#5d6f7d"; c2.textAlign = "right"; c2.fillText("dashed: current motion", W - 8, 16); c2.textAlign = "left";
}

// ---------- the scope
function rings() {
  const R = Math.hypot(V.W, V.H) / V.s;
  cx.strokeStyle = "#13212b"; cx.lineWidth = 1;
  for (let r = 5 * NM; r < R; r += 5 * NM) { cx.beginPath(); cx.arc(X(V.cx), Y(V.cy), r * V.s, 0, 7); cx.stroke(); }
  const r0 = Math.min(V.W, V.H) / 2 - 8;
  for (let d = 0; d < 360; d += 10) {
    const a = d * Math.PI / 180, len = d % 30 ? 5 : 11;
    cx.beginPath(); cx.moveTo(V.W / 2 + Math.sin(a) * r0, V.H / 2 - Math.cos(a) * r0);
    cx.lineTo(V.W / 2 + Math.sin(a) * (r0 - len), V.H / 2 - Math.cos(a) * (r0 - len)); cx.stroke();
  }
  const L = 5 * NM * V.s, x = V.W - 24 - L, y = V.H - 22;
  cx.strokeStyle = "#5d6f7d"; cx.beginPath(); cx.moveTo(x, y); cx.lineTo(x + L, y); cx.moveTo(x, y - 4); cx.lineTo(x, y + 4); cx.moveTo(x + L, y - 4); cx.lineTo(x + L, y + 4); cx.stroke();
  cx.fillStyle = "#5d6f7d"; cx.font = "12px Inter"; cx.textAlign = "center"; cx.fillText("5 NM", x + L / 2, y - 7); cx.textAlign = "left";
}
function forecast(tx, alpha, Tnow) {
  const u = Tnow - tx.t, p0 = tx.ac.hist[tx.ac.hist.length - 1];
  cx.imageSmoothingEnabled = true;
  tx.regions.forEach((R) => { cx.globalAlpha = alpha; cx.drawImage(R.oc, X(R.x0), Y(R.y1), (R.x1 - R.x0) * V.s, (R.y1 - R.y0) * V.s); });
  cx.lineWidth = 1.2;
  tx.abs.forEach((t, i) => { cx.strokeStyle = COL[tx.result.group[i]]; cx.globalAlpha = alpha * 0.55; path(cx, t.map((p) => [X(p[0]), Y(p[1])])); });
  cx.globalAlpha = alpha; cx.font = "12px Inter";
  LEADS.forEach((L, j) => {
    const R = tx.regions[j], passed = u >= L * 2;
    cx.fillStyle = passed ? (tx.check[j] ? "#7fd99a" : "#ff9f5a") : "#93a5b3";
    cx.fillText(`+${L * 2} s` + (passed ? (tx.check[j] ? " ✓ inside" : " ✗ outside") : ""), X(R.x1) + 4, Y((R.y0 + R.y1) / 2));
  });
  tx.result.readings.forEach((r, k) => {
    const E = tx.abs.filter((_, i) => tx.result.group[i] === k).map((t) => t[30]);
    if (!E.length) return;
    const e = [E.reduce((s, p) => s + p[0], 0) / E.length, E.reduce((s, p) => s + p[1], 0) / E.length];
    cx.fillStyle = COL[k]; cx.font = "600 12px Inter";
    cx.fillText(`${r.text}  ${r.n}/12`, X(e[0]) + 10, Y(e[1]) + 18 + 15 * k);
  });
  cx.globalAlpha = 1;
  if (u > 0) {
    const fl = tx.ac.flown, n = Math.min(fl.length, Math.floor(Math.min(u, 60) / 2) + 1);
    cx.strokeStyle = "#ffffff"; cx.lineWidth = 2; cx.setLineDash([2, 3]);
    path(cx, fl.slice(0, n).map((p) => [X(p0[0] + p[0] / 1000), Y(p0[1] + p[1] / 1000)])); cx.setLineDash([]);
  }
}
function aircraft(Tnow) {
  const sel = S.cur && S.pt >= PH.sbm ? S.cur.result : S.shown ? S.shown.result : null;
  const cands = sel ? sel.recipients.filter((c) => c.p >= 0.15).map((c) => c.cs) : [];
  for (const a of S.sc.aircraft) {
    const u = Tnow - a.t;
    if (u > 60) continue;
    const p = acPos(a, u), x = X(p[0]), y = Y(p[1]);
    const isSel = sel && a.cs === sel.aircraft, isCand = cands.includes(a.cs);
    const c = isSel ? "#ffffff" : "#7fd99a";
    cx.fillStyle = c;
    for (let k = 1; k <= 5; k++) { const q = acPos(a, u - 4 * k); cx.globalAlpha = 0.5 - k * 0.08; cx.beginPath(); cx.arc(X(q[0]), Y(q[1]), 2, 0, 7); cx.fill(); }
    cx.globalAlpha = 1;
    cx.beginPath(); cx.arc(x, y, 4.5, 0, 7); cx.fill();
    if (isCand || isSel) { cx.strokeStyle = "#f2c94c"; cx.lineWidth = isSel ? 2 : 1; cx.strokeRect(x - 9, y - 9, 18, 18); }
    cx.strokeStyle = c; cx.lineWidth = 1; cx.beginPath(); cx.moveTo(x + 5, y - 5); cx.lineTo(x + 22, y - 22); cx.stroke();
    cx.fillStyle = c; cx.font = "500 12px 'Roboto Mono', monospace";
    cx.fillText(a.cs, x + 25, y - 30);
    cx.fillText(`${String(Math.round(p[2] / 100)).padStart(3, "0")} ${Math.round(a.gs / 10)}`, x + 25, y - 16);
    if (isCand && sel.recipients[0].p < 0.6) {
      const pc = sel.recipients.find((r) => r.cs === a.cs).p;
      cx.fillStyle = "#f2c94c"; cx.font = "600 12px Inter"; cx.textAlign = "right"; cx.fillText(`${Math.round(pc * 100)} %`, x - 12, y + 20); cx.textAlign = "left";
    }
  }
}
const wv = $("wave"), wx = wv.getContext("2d");
function wave() {
  const r = wv.getBoundingClientRect(), d = devicePixelRatio || 1;
  if (wv.width !== Math.round(r.width * d)) { wv.width = Math.round(r.width * d); wv.height = Math.round(r.height * d); }
  wx.setTransform(d, 0, 0, d, 0, 0); wx.clearRect(0, 0, r.width, r.height);
  const minorOn = S.minor && S.minorT < 2.5 && S.phase !== "read";
  const talking = (S.phase === "read" && S.pt < PH.asr) || minorOn, now = performance.now() / 1000;
  for (let i = 0; i < 60; i++) {
    const h = talking && !reduced ? 0.25 + 0.75 * Math.abs(Math.sin(i * 0.7 + now * 9) * Math.sin(i * 0.23 + now * 3)) : 0.06;
    wx.fillStyle = talking ? "#7fd99a" : "#2a3a46";
    const bh = h * r.height; wx.fillRect(i * r.width / 60, (r.height - bh) / 2, r.width / 60 - 2, bh);
  }
  if (minorOn && S.minorShown !== S.minor) { S.minorShown = S.minor; $("said").innerHTML = `<em>Controller, to another aircraft:</em> “${esc(S.minor.said)}”`; }
}
function draw() {
  cx.clearRect(0, 0, V.W, V.H);
  rings();
  if (S.shown) forecast(S.shown, 1, S.T);
  if (S.cur && S.pt >= PH.ctp + 1.2) forecast(S.cur, Math.min(1, (S.pt - PH.ctp - 1.2) / 1.5), S.T);
  aircraft(S.T);
  $("clock").textContent = `t ${S.T >= 0 ? "+" : "−"}${Math.abs(S.T).toFixed(0).padStart(2, "0")} s`;
  const b = $("banner");
  if (S.phase === "read") { b.textContent = "Transmission on the frequency · the model reads it"; b.style.opacity = 1; }
  else if (S.minor && S.minorT < 2.5) { b.textContent = "Transmission on the frequency"; b.style.opacity = 1; }
  else b.style.opacity = 0;
  $("fill").style.width = ((S.T - S.tmin) / (S.tmax - S.tmin) * 100) + "%";
  wave();
}

// ---------- controls
$("scenes").innerHTML = D.map((s, j) => `<button data-k="${j}">${esc(s.title)}</button>`).join(" ");
$("scenes").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) load(+b.dataset.k); });
$("play").addEventListener("click", () => {
  if (!S.playing && S.T >= S.tmax) { load(S.k); return; }
  S.playing = !S.playing; $("play").textContent = S.playing ? "Pause" : "Play"; $("play").setAttribute("aria-pressed", String(!S.playing));
});
$("again").addEventListener("click", () => load(S.k));
$("speed").addEventListener("click", () => { S.speed = S.speed === 1 ? 2 : S.speed === 2 ? 0.5 : 1; $("speed").textContent = `Speed ${S.speed}×`; });
function marks() {
  const tl = $("tl"); tl.querySelectorAll(".mk").forEach((m) => m.remove());
  for (const t of S.sc.transmissions) {
    if (t.t < S.tmin || t.t > S.tmax) continue;
    const m = document.createElement("div"); m.className = "mk" + (t.featured ? "" : " minor");
    m.style.left = ((t.t - S.tmin) / (S.tmax - S.tmin) * 100) + "%"; tl.appendChild(m);
  }
}
$("tl").addEventListener("click", (e) => {
  const r = $("tl").getBoundingClientRect(), T = S.tmin + (e.clientX - r.left) / r.width * (S.tmax - S.tmin);
  S.T = T; S.phase = "fly"; S.cur = null; resetSide();
  S.i = S.feat.findIndex((t) => t.t > T); if (S.i < 0) S.i = S.feat.length;
  S.shown = S.i > 0 ? S.feat[S.i - 1] : null;
  S.done = new Set(S.sc.transmissions.filter((t) => !t.featured && t.t <= T));
});
const ro = new ResizeObserver(() => resize()); ro.observe(cv);
addEventListener("keydown", (e) => { if (e.key === " " && e.target === document.body) { e.preventDefault(); $("play").click(); } });

load(0);
let last = performance.now();
function frame(now) { const dt = Math.min(0.1, (now - last) / 1000); last = now; step(dt); draw(); requestAnimationFrame(frame); }
requestAnimationFrame(frame);
}

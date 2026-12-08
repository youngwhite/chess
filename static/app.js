"use strict";
// ---------------------------------------------------------------- 常量
const INIT_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR";
const FEN_MAP = { k: 1, a: 2, b: 3, n: 4, r: 5, c: 6, p: 7 };
const NAMES = { 1: "帥", 2: "仕", 3: "相", 4: "傌", 5: "俥", 6: "炮", 7: "兵",
  "-1": "將", "-2": "士", "-3": "象", "-4": "馬", "-5": "車", "-6": "砲", "-7": "卒" };
const M = 60, S = 80;                // 棋盘边距、格距
const X = c => M + c * S, Y = r => M + r * S;
const RED = 1, BLACK = -1;
const AI_NAME = { [RED]: "AI 棋手 A", [BLACK]: "AI 棋手 B" };   // A 执红、B 执黑
// 某盘棋里某一方的称呼：自我对弈 → AI 棋手 A/B，人机对弈 → 你 / AI 棋手 X
function sideName(g, side) {
  const label = g ? (side === RED ? g.red : g.black) : "AI";
  if (g && g.online) return label;
  if (label === "人" || label === "你") return "你";
  return AI_NAME[side];
}
// 古风配色：朱砂、墨、旧纸、青玉、琥珀
// A（红）用朱红，B（黑）用靛青 + 虚线：色弱时靠明暗和线型也能分清
const C_RED = "#c0392b", C_BLACK = "#2d4a7a", C_DRAW = "#b39b6e", C_BLUE = "#2f6a5e", C_ORANGE = "#c46a1c";
const DASH_B = [7, 4];
const C_MARK = "#f2c230", C_SEL = "#2f8f7a", C_GOLD = "#c9a24d", C_CHECK = "#ff5a1f";
// 棋子样式。contrast（标准）：深红 / 炭黑实心棋子 + 象牙色字，哑光质感；
// 两方明暗不同，且红黑两方的字本来就不同（帥/將、仕/士、相/象…），色弱也能分清。
const PIECE_STYLES = {
  contrast: {
    [1]: { face: "url(#faceRed)", ink: "#fbf1dd", ring: "#ecd9b4", edge: "#4a0c07" },
    [-1]: { face: "url(#faceBlack)", ink: "#f3ecdc", ring: "#d9ccb0", edge: "#000000" },
  },
  classic: {
    [1]: { face: "url(#pieceFace)", ink: "#a3241a", ring: "#a3241a", edge: "#5a3a1e" },
    [-1]: { face: "url(#pieceFace)", ink: "#1e1611", ring: "#1e1611", edge: "#5a3a1e" },
  },
};

const st = {
  status: null, metrics: [], games: [], game: null, positions: [], ply: 0,
  playing: true, follow: true, speed: 600, arrows: true, timer: null, lastTick: 0,
  mode: "watch", play: null, flip: false, sel: null, thinking: false, elo: null,
  view: "home",   // home 主界面 / train 训练观战 / play 人机对弈 / analyze 分析棋路
};
// 屏幕坐标（棋盘翻转时红方在上）
const vc = c => st.flip ? 8 - c : c, vr = r => st.flip ? 9 - r : r;
const PX = sq => X(vc(sq % 9)), PY = sq => Y(vr(Math.floor(sq / 9)));

const $ = s => document.querySelector(s);
const api = (p, opt) => fetch(p, opt).then(r => r.json());
const pct = v => v == null ? "—" : (v * 100).toFixed(0) + "%";

function parseFen(fen) {
  const b = [];
  for (const row of fen.split("/")) for (const ch of row) {
    if (/\d/.test(ch)) for (let i = 0; i < +ch; i++) b.push(0);
    else { const v = FEN_MAP[ch.toLowerCase()]; b.push(ch === ch.toUpperCase() ? v : -v); }
  }
  return b;
}

// ---------------------------------------------------------------- 棋盘绘制
const svgNS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) {
  const e = document.createElementNS(svgNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

let layerPieces, layerMarks, layerArrows;

// 棋子文字精确居中：楷体的字形在字框里偏下、偏左右不一，按每个字的实际墨迹算偏移（结果缓存）
const PIECE_FONT = '"Kaiti SC", STKaiti, KaiTi, serif', PIECE_FONT_SIZE = 38;
const glyphCache = {};
function glyphOffset(ch) {
  if (glyphCache[ch]) return glyphCache[ch];
  const c = (glyphOffset.ctx ||= document.createElement("canvas").getContext("2d"));
  c.font = `700 ${PIECE_FONT_SIZE}px ${PIECE_FONT}`;
  c.textAlign = "center"; c.textBaseline = "alphabetic";     // 与 SVG 默认基线一致
  const m = c.measureText(ch);
  const off = {
    x: -((m.actualBoundingBoxRight - m.actualBoundingBoxLeft) / 2),
    y: (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2,   // 基线放到这里，墨迹中心正好落在 0
  };
  return (glyphCache[ch] = off);
}
function drawBoardBase() {
  // 棋盘翻转时，右侧上下两张棋手卡片也跟着对调：自己的卡片永远在下面
  document.querySelector(".panel").classList.toggle("flipped", st.flip);
  const svg = $("#board");
  svg.innerHTML = "";
  const defs = el("defs", {}, svg);
  const wood = el("linearGradient", { id: "wood", x1: 0, y1: 0, x2: 1, y2: 1 }, defs);
  el("stop", { offset: "0", "stop-color": "#ecd3a0" }, wood);
  el("stop", { offset: "0.55", "stop-color": "#dfbf86" }, wood);
  el("stop", { offset: "1", "stop-color": "#c9a266" }, wood);
  // 棋子：象牙色木面，红黑两方只是字和内圈的颜色不同（传统实木棋子的样子）
  const face = el("radialGradient", { id: "pieceFace", cx: "38%", cy: "32%", r: "75%" }, defs);
  el("stop", { offset: "0", "stop-color": "#fdf1d4" }, face);
  el("stop", { offset: "0.65", "stop-color": "#e8cc93" }, face);
  el("stop", { offset: "1", "stop-color": "#c79d5c" }, face);
  // 哑光实心棋子：中心到边缘只有轻微明暗变化
  const faceRed = el("radialGradient", { id: "faceRed", cx: "45%", cy: "40%", r: "65%" }, defs);
  el("stop", { offset: "0", "stop-color": "#bf3227" }, faceRed);
  el("stop", { offset: "0.8", "stop-color": "#a8261d" }, faceRed);
  el("stop", { offset: "1", "stop-color": "#831a13" }, faceRed);
  const faceBlack = el("radialGradient", { id: "faceBlack", cx: "45%", cy: "40%", r: "65%" }, defs);
  el("stop", { offset: "0", "stop-color": "#3b3a38" }, faceBlack);
  el("stop", { offset: "0.8", "stop-color": "#2a2928" }, faceBlack);
  el("stop", { offset: "1", "stop-color": "#151413" }, faceBlack);
  const sh = el("filter", { id: "pieceShadow", x: "-30%", y: "-30%", width: "160%", height: "160%" }, defs);
  el("feDropShadow", { dx: 0, dy: 3, stdDeviation: 2.2, "flood-color": "#1a0f06", "flood-opacity": 0.55 }, sh);
  // 木纹
  const grain = el("pattern", { id: "grain", width: 760, height: 24, patternUnits: "userSpaceOnUse" }, defs);
  el("path", { d: "M0 6 Q190 2 380 7 T760 5 M0 17 Q200 21 400 15 T760 18", stroke: "#a77a40", "stroke-width": 1, fill: "none", opacity: 0.18 }, grain);
  for (const [id, col] of [["arrBlue", C_BLUE], ["arrOrange", C_ORANGE]]) {
    const mk = el("marker", { id, viewBox: "0 0 10 10", refX: 6, refY: 5, markerWidth: 3.2, markerHeight: 3.2, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: col }, mk);
  }
  el("rect", { x: 4, y: 4, width: 752, height: 832, rx: 10, fill: "#4a2e17", stroke: C_GOLD, "stroke-width": 2 }, svg);
  el("rect", { x: 14, y: 14, width: 732, height: 812, rx: 4, fill: "url(#wood)", stroke: "#2a1a0c", "stroke-width": 2 }, svg);
  el("rect", { x: 14, y: 14, width: 732, height: 812, rx: 4, fill: "url(#grain)" }, svg);
  el("rect", { x: 20, y: 20, width: 720, height: 800, rx: 2, fill: "none", stroke: C_GOLD, "stroke-width": 1, opacity: 0.7 }, svg);
  const g = el("g", { stroke: "#5b3a1e", "stroke-width": 2, fill: "none" }, svg);
  el("rect", { x: X(0) - 6, y: Y(0) - 6, width: 8 * S + 12, height: 9 * S + 12, "stroke-width": 4 }, g);
  for (let r = 0; r < 10; r++) el("line", { x1: X(0), y1: Y(r), x2: X(8), y2: Y(r) }, g);
  for (let c = 0; c < 9; c++) {
    if (c === 0 || c === 8) el("line", { x1: X(c), y1: Y(0), x2: X(c), y2: Y(9) }, g);
    else { el("line", { x1: X(c), y1: Y(0), x2: X(c), y2: Y(4) }, g); el("line", { x1: X(c), y1: Y(5), x2: X(c), y2: Y(9) }, g); }
  }
  for (const [r0, r1] of [[0, 2], [7, 9]]) {
    el("line", { x1: X(3), y1: Y(r0), x2: X(5), y2: Y(r1) }, g);
    el("line", { x1: X(5), y1: Y(r0), x2: X(3), y2: Y(r1) }, g);
  }
  // 炮位、兵位标记
  const marks = [[2, 1], [2, 7], [7, 1], [7, 7]];
  for (const r of [3, 6]) for (const c of [0, 2, 4, 6, 8]) marks.push([r, c]);
  for (const [r, c] of marks) for (const dx of [-1, 1]) for (const dy of [-1, 1]) {
    if ((c === 0 && dx < 0) || (c === 8 && dx > 0)) continue;
    const x = X(c) + dx * 6, y = Y(r) + dy * 6;
    el("polyline", { points: `${x + dx * 14},${y} ${x},${y} ${x},${y + dy * 14}`, "stroke-width": 1.6 }, g);
  }
  const t = { fill: "#6e4520", "font-size": 46, "font-family": "Libian SC, STLiti, LiSu, Kaiti SC, STKaiti, KaiTi, serif", "text-anchor": "middle", "dominant-baseline": "central", opacity: 0.85 };
  el("text", { ...t, x: X(1.5), y: Y(4.5) }, svg, "楚 河");
  el("text", { ...t, x: X(6.5), y: Y(4.5) }, svg, "漢 界");
  const lbl = { fill: "#6e4520", "font-size": 14, "text-anchor": "middle", "font-family": "Kaiti SC, STKaiti, KaiTi, serif" };
  for (let c = 0; c < 9; c++) {
    el("text", { ...lbl, x: X(c), y: 26 }, svg, st.flip ? "一二三四五六七八九"[c] : String(c + 1));
    el("text", { ...lbl, x: X(c), y: 826 }, svg, st.flip ? String(9 - c) : "九八七六五四三二一"[c]);
  }
  layerMarks = el("g", {}, svg);
  layerPieces = el("g", {}, svg);
  layerArrows = el("g", {}, svg);
}

function drawPosition() {
  const board = st.positions[st.ply] || parseFen(INIT_FEN);
  layerPieces.innerHTML = ""; layerMarks.innerHTML = ""; layerArrows.innerHTML = "";
  const moves = st.game ? st.game.moves : [];
  const last = st.ply > 0 ? moves[st.ply - 1] : null;
  if (last) {
    const fr = Math.floor(last.m / 90);
    el("circle", { cx: PX(fr), cy: PY(fr), r: 10, fill: C_MARK, stroke: "#2a1a0c", "stroke-width": 2 }, layerMarks);
  }
  const lastTo = last ? last.m % 90 : -1;
  board.forEach((p, sq) => {
    if (!p) return;
    const g = el("g", { transform: `translate(${PX(sq)},${PY(sq)})` }, layerPieces);
    if (sq === lastTo) {   // 上一步落点：金色粗圈 + 深色描边，红黑棋子上都看得清
      el("circle", { r: 42, fill: "none", stroke: "#2a1a0c", "stroke-width": 8, opacity: 0.55 }, g);
      el("circle", { r: 42, fill: "none", stroke: C_MARK, "stroke-width": 5 }, g);
    }
    if (sq === st.sel) el("circle", { r: 43, fill: C_SEL, opacity: 0.45 }, g);
    const ps = (PIECE_STYLES[prefs.pieceStyle] || PIECE_STYLES.contrast)[p > 0 ? 1 : -1];
    el("circle", { r: 35, fill: ps.face, stroke: ps.edge, "stroke-width": 2, filter: "url(#pieceShadow)" }, g);
    el("circle", { r: 33.5, fill: "none", stroke: "#ffffff", "stroke-width": 1, opacity: 0.12 }, g);   // 边缘一圈细高光
    el("circle", { r: 29, fill: "none", stroke: ps.ring, "stroke-width": 1.6, opacity: 0.85 }, g);
    const off = glyphOffset(NAMES[p]);
    el("text", { "text-anchor": "middle", fill: ps.ink, "font-size": PIECE_FONT_SIZE, "font-weight": 700,
      "font-family": PIECE_FONT, x: off.x, y: off.y }, g, NAMES[p]);
  });
  // 将军提示
  if (last && last.chk) {
    const ksq = board.indexOf(last.s === RED ? -1 : 1);
    if (ksq >= 0) el("circle", { cx: PX(ksq), cy: PY(ksq), r: 42, fill: "none", stroke: C_CHECK, "stroke-width": 5, "stroke-dasharray": "9 6" }, layerMarks);
  }
  // 下一步的候选着法箭头
  const next = moves[st.ply];
  if (st.arrows && next && next.c) {
    next.c.slice(0, 4).forEach(([m, , p]) => {
      if (p < 0.02 && m !== next.m) return;
      const fr = Math.floor(m / 90), to = m % 90;
      const x1 = PX(fr), y1 = PY(fr), x2 = PX(to), y2 = PY(to);
      const len = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / len, uy = (y2 - y1) / len;
      const chosen = m === next.m;
      const col = chosen ? C_ORANGE : C_BLUE;
      el("line", { x1: x1 + ux * 20, y1: y1 + uy * 20, x2: x2 - ux * 22, y2: y2 - uy * 22, stroke: col,
        "stroke-width": 5 + p * 12, "stroke-linecap": "round", opacity: 0.35 + 0.6 * Math.min(1, p * 2),
        "marker-end": `url(#${chosen ? "arrOrange" : "arrBlue"})` }, layerArrows);
      const tx = x2 - ux * 46, ty = y2 - uy * 46;
      el("rect", { x: tx - 22, y: ty - 11, width: 44, height: 22, rx: 11, fill: col, opacity: 0.9 }, layerArrows);
      el("text", { x: tx, y: ty, fill: "#fff", "font-size": 13, "font-weight": 600, "text-anchor": "middle", "dominant-baseline": "central" }, layerArrows, (p * 100).toFixed(0) + "%");
    });
  }
  // 人机对弈：选中棋子后标出可走的位置
  if (st.sel != null && st.play && st.play.legal) {
    for (const m of st.play.legal) {
      if (Math.floor(m / 90) !== st.sel) continue;
      const to = m % 90;
      el("circle", { cx: PX(to), cy: PY(to), r: board[to] ? 41 : 11, fill: board[to] ? "none" : C_SEL,
        stroke: board[to] ? C_SEL : "none", "stroke-width": 4, opacity: 0.85 }, layerArrows);
    }
  }
}

// ---------------------------------------------------------------- 落子声音（Web Audio 实时合成，无需音频文件）
const sound = { on: true, ctx: null };

// ---------------------------------------------------------------- 游戏设置（保存在本浏览器）
// 终局方式（和 xiangqi.Game.status 的 reason 对应）
const END_REASONS = ["将死", "困毙", "长将判负", "超步数", "无吃子", "重复局面"];
const DEFAULT_PREFS = { pieceStyle: "contrast", sfxSource: "wood", sound: true, voice: true, volume: 100, arrows: true, speed: 600, side: 1, sims: 200, train: true };
const prefs = (() => {
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem("xq-prefs") || "{}");
    if (saved.sound === undefined && localStorage.getItem("xq-sound") === "off") saved.sound = false;   // 兼容旧设置
  } catch (e) { /* 无痕模式等 */ }
  const p = { ...DEFAULT_PREFS, ...saved };
  p.sfxSource = "wood"; p.voice = true;   // 设置里已去掉这两项：固定用木棋子音效，将军 / 绝杀语音常开
  return p;
})();
sound.on = prefs.sound;

function savePrefs() {
  try { localStorage.setItem("xq-prefs", JSON.stringify(prefs)); } catch (e) { /* 忽略 */ }
}

// 把设置应用到页面（工具栏开关、声音、箭头、速度）
function applyPrefs() {
  sound.on = prefs.sound;
  $("#soundOn").checked = prefs.sound;
  if (sound.vol) sound.vol.gain.value = prefs.volume / 100;
  syncSoundLabel();
  st.arrows = prefs.arrows; $("#arrows").checked = prefs.arrows;
  st.speed = prefs.speed; $("#speed").value = String(prefs.speed);
  drawPosition();
}

function setPref(key, value) {
  prefs[key] = value;
  savePrefs();
  applyPrefs();
  renderSettings();
}

function renderSettings() {
  $("#setVolume").value = prefs.volume;
  $("#setVolumeVal").textContent = prefs.volume;
  $("#setVolume").disabled = !prefs.sound;
  $("#setArrows").checked = prefs.arrows;
  $("#setPieceStyle").value = prefs.pieceStyle;
  $("#setSpeed").value = String(prefs.speed);
}

function openSettings() {
  renderSettings();
  $("#homeInner").classList.add("wide");
  $("#homeMenu").style.display = "none";
  $("#settingsPanel").style.display = "";
}

function closeSettings() {
  $("#homeInner").classList.remove("wide");
  $("#settingsPanel").style.display = "none";
  $("#homeMenu").style.display = "";
}

function audioCtx() {
  if (!sound.ctx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    sound.ctx = new AC();
    sound.ctx.onstatechange = syncSoundLabel;
  }
  if (sound.ctx.state === "suspended") sound.ctx.resume().then(syncSoundLabel, syncSoundLabel);
  return sound.ctx;
}

// 浏览器要求先点击页面才允许出声：没解锁时在工具栏上明显提示
function syncSoundLabel() {
  const label = $("#soundLabel"), text = $("#soundText");
  if (!label) return;
  const locked = sound.on && (!sound.ctx || sound.ctx.state !== "running");
  label.classList.toggle("locked", locked);
  text.textContent = locked ? "🔇 点此开声音" : sound.on ? "🔊" : "🔈";
  label.title = locked ? "浏览器需要先点击页面才允许出声" : sound.on ? "落子声：开" : "落子声：关";
}

// 声音积木：衰减噪声（经过滤波）和衰减正弦，所有声音都由它们拼出来
function noiseHit(ctx, t, { len, type = "bandpass", freq, q = 1, gain, power = 5, out }) {
  const n = Math.max(1, Math.floor(ctx.sampleRate * len));
  const buf = ctx.createBuffer(1, n, ctx.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / n, power);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  const f = ctx.createBiquadFilter();
  f.type = type; f.frequency.value = freq; f.Q.value = q;
  const g = ctx.createGain();
  g.gain.value = gain;
  src.connect(f).connect(g).connect(out || ctx.destination);
  src.start(t);
}

function tone(ctx, t, { f0, f1 = f0, len, gain, type = "sine", attack = 0.002, out }) {
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = type;
  o.frequency.setValueAtTime(f0, t);
  if (f1 !== f0) o.frequency.exponentialRampToValueAtTime(f1, t + len * 0.6);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(gain, t + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t + len);
  o.connect(g).connect(out || ctx.destination);
  o.start(t); o.stop(t + len + 0.02);
}

// ---------------------------------------------------------------- 落子 / 吃子：硬木棋子拍在木棋盘上
// 模态合成：① 2~4 毫秒的宽带击打噪声（清脆的“啪”）② 木头的几个固有振动频率，越高衰减越快 ③ 一点棋盘低频
function woodClack(ctx, t, { gain = 0.8, pitch = 1, bright = 1, out }) {
  noiseHit(ctx, t, { len: 0.0035, type: "highpass", freq: 1800, q: 0.7, gain: gain * 1.5 * bright, power: 1.5, out });
  noiseHit(ctx, t, { len: 0.012, freq: 2600 * pitch, q: 1.2, gain: gain * 0.6 * bright, power: 3, out });
  const modes = [[1180, 1, 0.085], [1870, 0.72, 0.06], [2650, 0.5, 0.042], [3720, 0.32, 0.03], [5100, 0.18, 0.02]];
  for (const [f, a, d] of modes) {
    const o = osc(ctx, t, "sine", f * pitch, f * pitch, 0, d);
    o.connect(envGain(ctx, t, gain * a * 0.32, 0.0008, d)).connect(out);
  }
  const b = osc(ctx, t, "sine", 240 * pitch, 165 * pitch, 0.03, 0.07);
  b.connect(envGain(ctx, t, gain * 0.32, 0.001, 0.07)).connect(out);
}

// 落子：一声清脆的“啪”，紧跟一个很小的回弹（棋子落定）；每次音高略有不同，听起来不机械
function synthMove(ctx, t, out) {
  const p = 0.96 + Math.random() * 0.08;
  woodClack(ctx, t, { gain: 0.85, pitch: p, out });
  woodClack(ctx, t + 0.014 + Math.random() * 0.006, { gain: 0.13, pitch: p * 1.03, out });
}

// 吃子：先“咔”（拿起的子磕到对方棋子，更高更硬），再重重“啪”在棋盘上
function synthCapture(ctx, t, out) {   // 一声更重、更低的“啪”
  const p = 0.97 + Math.random() * 0.06;
  woodClack(ctx, t, { gain: 1.0, pitch: 0.9 * p, out });
  const b = osc(ctx, t, "sine", 150, 95, 0.05, 0.12);
  b.connect(envGain(ctx, t, 0.35, 0.002, 0.12)).connect(out);
}

// 将军：两声短促的上行提示音
// ---------------------------------------------------------------- 将军 / 绝杀：战鼓 + 大锣 + 大厅混响
// 包络：t 起音，attack 秒达到 peak，len 秒后衰减到几乎无声
function envGain(ctx, t, peak, attack, len) {
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.linearRampToValueAtTime(peak, t + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t + len);
  return g;
}
function osc(ctx, t, type, f0, f1, glide, len) {
  const o = ctx.createOscillator();
  o.type = type;
  o.frequency.setValueAtTime(f0, t);
  if (f1 !== f0) o.frequency.exponentialRampToValueAtTime(f1, t + glide);
  o.start(t); o.stop(t + len + 0.05);
  return o;
}
function send(node, out) {                // 同时送到干声和混响
  node.connect(out);
  if (out.reverb) node.connect(out.reverb);
}

// 战鼓：鼓皮的“啪” + 鼓腔的“咚”（音高下滑） + 超低频的胸腔震动
function warDrum(ctx, t, { gain = 0.8, pitch = 1, out }) {
  noiseHit(ctx, t, { len: 0.07, type: "lowpass", freq: 900, q: 0.7, gain: gain * 0.9, power: 3, out });
  const body = osc(ctx, t, "sine", 150 * pitch, 52 * pitch, 0.12, 0.6);
  body.connect(envGain(ctx, t, gain * 1.1, 0.004, 0.6)).connect(out);
  const sub = osc(ctx, t, "sine", 70 * pitch, 38 * pitch, 0.25, 0.9);
  const subG = envGain(ctx, t, gain * 0.9, 0.01, 0.9);
  sub.connect(subG); send(subG, out);
  const skin = osc(ctx, t, "triangle", 260 * pitch, 140 * pitch, 0.06, 0.18);
  skin.connect(envGain(ctx, t, gain * 0.25, 0.002, 0.18)).connect(out);
}

// 大锣：九个不成谐波的泛音，每个由两个略微失谐的振荡器组成（“嗡嗡”的颤动）；
// 越高的泛音起得越慢（锣声敲下去后会“涨”起来），音高先略高再落回
function bigGong(ctx, t, { base = 98, len = 2.6, gain = 0.6, out }) {
  noiseHit(ctx, t, { len: 0.12, freq: 380, q: 0.6, gain: gain * 1.1, power: 2, out });
  const partials = [[1, 1], [1.48, 0.72], [1.97, 0.58], [2.43, 0.46], [2.94, 0.36], [3.56, 0.27], [4.21, 0.19], [5.03, 0.13], [6.1, 0.08]];
  for (const [ratio, amp] of partials) {
    for (const det of [-0.0035, 0.0035]) {
      const f = base * ratio * (1 + det);
      const o = osc(ctx, t, "sine", f * 1.018, f, 0.5, len);
      const g = envGain(ctx, t, gain * amp * 0.55, 0.006 + ratio * 0.035, len * (1.25 - ratio * 0.09));
      o.connect(g); send(g, out);
    }
  }
}

// 镲片：长尾的高频噪声
function crash(ctx, t, { gain = 0.3, len = 2.4, out }) {
  noiseHit(ctx, t, { len, type: "highpass", freq: 4200, q: 0.5, gain, power: 2.2, out });
  if (out.reverb) noiseHit(ctx, t, { len, type: "highpass", freq: 4200, q: 0.5, gain: gain * 0.6, power: 2.2, out: out.reverb });
}

// 将军：两声战鼓（咚、咚），接一记低沉的大锣
function synthCheck(ctx, t, out) {
  warDrum(ctx, t, { gain: 0.75, out });
  warDrum(ctx, t + 0.17, { gain: 0.95, pitch: 0.92, out });
  bigGong(ctx, t + 0.34, { base: 98, len: 1.2, gain: 0.62, out });
}

// 绝杀：越敲越快的鼓点 → 双鼓重击 → 巨锣 + 镲片 + 超低频轰鸣
function synthMate(ctx, t, out) {
  let tt = t;
  for (let i = 0; i < 9; i++) {
    warDrum(ctx, tt, { gain: 0.36 + i * 0.04, pitch: 1.05, out });
    tt += 0.17 - i * 0.012;
  }
  warDrum(ctx, tt, { gain: 0.62, pitch: 0.85, out });
  warDrum(ctx, tt + 0.05, { gain: 0.62, pitch: 0.8, out });
  const hit = tt + 0.05;
  bigGong(ctx, hit, { base: 62, len: 1.6, gain: 0.5, out });
  bigGong(ctx, hit, { base: 93, len: 1.2, gain: 0.22, out });
  crash(ctx, hit, { gain: 0.26, len: 1.2, out });
  const boom = osc(ctx, hit, "sine", 48, 30, 0.6, 1.2);
  const bg = envGain(ctx, hit, 0.42, 0.06, 1.2);
  boom.connect(bg); send(bg, out);
  return hit - t;   // 返回重击的时刻，语音在那之后喊
}

// 语音播报（浏览器自带的中文语音合成）
let zhVoice = null;
function pickVoice() {
  const vs = window.speechSynthesis ? speechSynthesis.getVoices() : [];
  zhVoice = vs.find(v => /zh[-_]CN/i.test(v.lang)) || vs.find(v => /^zh/i.test(v.lang)) || null;
}
if (window.speechSynthesis) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }

function speak(text, { delay = 0, pitch = 1, rate = 1.05 } = {}) {
  if (!window.speechSynthesis) return;
  setTimeout(() => {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "zh-CN";
    if (zhVoice) u.voice = zhVoice;
    u.pitch = pitch; u.rate = rate; u.volume = Math.min(1, prefs.volume / 100);
    speechSynthesis.speak(u);
  }, delay);
}

function announce(text, opts) {   // 对局中的语音：受“语音播报”开关控制
  if (!prefs.voice || !sound.on || document.hidden) return;
  speak(text, opts);
}

// 语音参数（对局和试听共用）
const VOICE_CHECK = { pitch: 0.65, rate: 0.85 }, VOICE_MATE = { pitch: 0.55, rate: 0.8 };

// ---------------------------------------------------------------- 真实采样（本机 GarageBand 的木鱼、鼓、镲、冲击音）
// tools/build_samples.py 整理到 local_samples/；没有时自动用合成音效
const samples = { bufs: {}, ready: false };

async function loadSamples() {
  let m = null;
  try { m = await api("/local_samples/manifest.json"); } catch (e) { /* 没有采样 */ }
  if (m && m.samples) {
    const dec = new OfflineAudioContext(1, 1, 44100);
    await Promise.all(Object.entries(m.samples).map(async ([k, f]) => {
      try {
        const buf = await dec.decodeAudioData(await (await fetch("/local_samples/" + f)).arrayBuffer());
        let peak = 0;
        for (const v of buf.getChannelData(0)) peak = Math.max(peak, Math.abs(v));
        samples.bufs[k] = { buf, peak };
      } catch (e) { /* 单个文件坏了就跳过 */ }
    }));
  }
  samples.ready = ["wood1", "wood2", "wood4", "wood5", "impact", "kick_heavy"].every(k => samples.bufs[k]);
  renderSfxSource();
}

// 播放一个采样：自动按峰值归一化，可变速、滤波、截短（尾部淡出）、送混响
function smp(ctx, t, key, out, { rate = 1, gain = 1, len = null, lp = null, hp = null, rev = 0 } = {}) {
  const s = samples.bufs[key];
  if (!s) return 0;
  const src = ctx.createBufferSource();
  src.buffer = s.buf;
  src.playbackRate.value = rate;
  let node = src;
  for (const [type, f] of [["highpass", hp], ["lowpass", lp]]) {
    if (!f) continue;
    const flt = ctx.createBiquadFilter(); flt.type = type; flt.frequency.value = f;
    node.connect(flt); node = flt;
  }
  const g = ctx.createGain(), level = (s.peak > 0 ? 0.9 / s.peak : 1) * gain;
  g.gain.setValueAtTime(level, t);
  if (len) { g.gain.setValueAtTime(level, t + len * 0.55); g.gain.exponentialRampToValueAtTime(0.0001, t + len); }
  node.connect(g); g.connect(out);
  if (rev && out.reverb) { const r = ctx.createGain(); r.gain.value = rev; g.connect(r).connect(out.reverb); }
  src.start(t);
  if (len) src.stop(t + len + 0.02);
  return len || s.buf.duration / rate;
}

// 落子：真木头的“嗒”（两种木鱼随机，音高随机 ±6%），底下一点棋盘闷响
function sampleMove(ctx, t, out) {
  const r = 0.94 + Math.random() * 0.12;
  smp(ctx, t, Math.random() < 0.5 ? "wood2" : "wood5", out, { rate: r, gain: 0.8, len: 0.08, hp: 300 });
  smp(ctx, t, "kick_deep", out, { rate: 1.6, gain: 0.16, len: 0.08, lp: 260 });
}
// 吃子：高一点的“咔”（两子相撞）→ 低一点、更重的“啪”
function sampleCapture(ctx, t, out) {   // 一声更重、更低的“啪”
  const r = 0.96 + Math.random() * 0.08;
  smp(ctx, t, "wood4", out, { rate: 0.85 * r, gain: 0.95, len: 0.12, hp: 200 });
  smp(ctx, t, "kick_heavy", out, { rate: 1.3, gain: 0.3, len: 0.12, lp: 400 });
}
// 将军：重低音鼓 + 电影感冲击音 + 一声短镲（游戏里技能命中的“轰”）
function sampleCheck(ctx, t, out) {
  smp(ctx, t, "kick_heavy", out, { gain: 0.75, len: 0.5, rev: 0.25 });
  smp(ctx, t, "impact", out, { gain: 0.7, rev: 0.4 });
  smp(ctx, t + 0.02, "crash_short", out, { gain: 0.18, len: 0.35 });
  return 0.4;
}
// 绝杀：越敲越快的鼓 → 重鼓 + 长“轰” + 冲击音 + 大镲
function sampleMate(ctx, t, out) {
  let tt = t;
  for (let i = 0; i < 7; i++) {
    smp(ctx, tt, "tom", out, { rate: 0.9, gain: 0.3 + i * 0.05, len: 0.3, rev: 0.2 });
    tt += 0.16 - i * 0.014;
  }
  const hit = tt + 0.04;
  smp(ctx, hit, "kick_heavy", out, { gain: 0.8, len: 0.6, rev: 0.3 });
  smp(ctx, hit, "boom", out, { gain: 0.6, len: 1.2 });
  smp(ctx, hit, "impact", out, { gain: 0.55, rev: 0.4 });
  smp(ctx, hit + 0.02, "crash_big", out, { gain: 0.28, len: 1.2 });
  return hit - t;
}

// ---------------------------------------------------------------- 木棋子（默认）：物理建模生成的“木棋子拍在木棋盘上”
// tools/gen_piece_sfx.py 生成到 static/sfx/，落子、吃子各 6 个略有差别的版本，每次随机挑一个（不连续重复），
// 再加 ±3% 的音高浮动，听起来不机械。全部是代码算出来的，不用外部录音。
const wood = { move: [], capture: [], last: {}, ready: false };

async function loadWood() {
  const dec = new OfflineAudioContext(1, 1, 44100);
  await Promise.all(["move", "capture"].flatMap(kind => [1, 2, 3, 4, 5, 6].map(async i => {
    try {
      const buf = await dec.decodeAudioData(await (await fetch(`/sfx/${kind}_${i}.wav`)).arrayBuffer());
      wood[kind].push(buf);
    } catch (e) { /* 缺文件就少一个版本 */ }
  })));
  wood.ready = wood.move.length > 0 && wood.capture.length > 0;
  renderSfxSource();
}

function woodHit(ctx, t, kind, out) {
  const list = wood[kind];
  let i = Math.floor(Math.random() * list.length);
  if (list.length > 1 && i === wood.last[kind]) i = (i + 1) % list.length;
  wood.last[kind] = i;
  const src = ctx.createBufferSource();
  src.buffer = list[i];
  src.playbackRate.value = 0.97 + Math.random() * 0.06;
  const g = ctx.createGain();
  g.gain.value = kind === "capture" ? 1.0 : 0.9;
  src.connect(g).connect(out.vol || out);
  src.start(t);
  return list[i].duration;
}

// 分发：默认木棋子；也可以在设置里换成木鱼采样或旧的合成音
const sfxSrc = () => prefs.sfxSource === "wood" && wood.ready ? "wood"
  : prefs.sfxSource !== "synth" && samples.ready ? "sample" : wood.ready && prefs.sfxSource !== "synth" ? "wood" : "synth";
const useSamples = () => sfxSrc() === "sample";
function soundMove(ctx, t, out) { const s = sfxSrc(); return s === "wood" ? woodHit(ctx, t, "move", out) : s === "sample" ? sampleMove(ctx, t, out) : synthMove(ctx, t, out); }
function soundCapture(ctx, t, out) { const s = sfxSrc(); return s === "wood" ? woodHit(ctx, t, "capture", out) : s === "sample" ? sampleCapture(ctx, t, out) : synthCapture(ctx, t, out); }
function soundCheck(ctx, t, out) { return useSamples() ? sampleCheck(ctx, t, out) : synthCheck(ctx, t, out); }
function soundMate(ctx, t, out) { return useSamples() ? sampleMate(ctx, t, out) : synthMate(ctx, t, out); }

function renderSfxSource() {
  const sel = $("#setSfxSource");
  if (!sel) return;
  sel.querySelector('option[value="sample"]').disabled = !samples.ready;
  sel.querySelector('option[value="wood"]').disabled = !wood.ready;
  sel.value = sfxSrc();
}

// ---------------------------------------------------------------- 人声“将军 / 绝杀 / 困毙”
// 只有一种音色：本地 CosyVoice 生成的“游戏解说”（tools/gen_cosy_voices.py）；缺文件时退回浏览器语音合成
const voiceClips = { manifest: null, voice: null, bufs: {} };

async function loadVoiceClips() {
  try { voiceClips.manifest = await api("/voice/manifest.json"); } catch (e) { voiceClips.manifest = null; }
  const m = voiceClips.manifest;
  const want = m && m.default;
  if (!want || !m.voices.some(v => v.id === want)) { voiceClips.voice = null; voiceClips.bufs = {}; return; }
  if (voiceClips.voice === want && Object.keys(voiceClips.bufs).length) return;
  const bufs = {};
  await Promise.all(["check", "mate", "stale"].map(async key => {
    try {
      const ab = await (await fetch(`/voice/${want}/${key}.wav`)).arrayBuffer();
      const buf = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(ab);
      bufs[key] = { buf, ...trimSilence(buf) };
    } catch (e) { /* 缺文件就用浏览器语音 */ }
  }));
  voiceClips.voice = want;
  voiceClips.bufs = bufs;
}

// 人声：原声直接播放，只统一音量（不做均衡、压缩、混响、限幅），保持干净
function playVoiceClip(ctx, t, key, out) {
  const c = voiceClips.bufs[key];
  if (!c) return 0;
  const src = ctx.createBufferSource();
  src.buffer = c.buf;
  const g = ctx.createGain();
  g.gain.value = c.peak > 0 ? Math.min(4, 0.85 / c.peak) : 1;
  src.connect(g).connect(out.vol || out);
  src.start(t, c.start, c.dur);
  return c.dur;
}

// ---------------------------------------------------------------- 自定义配音（你的录音优先于内置音效）
const custom = { list: {}, bufs: {} };   // 槽位 → 服务器上的文件信息；槽位 → 解码后的音频

// 去掉首尾静音，并记下峰值用于音量归一化
function trimSilence(buf) {
  const d = buf.getChannelData(0);
  let peak = 0;
  for (let i = 0; i < d.length; i++) peak = Math.max(peak, Math.abs(d[i]));
  const thr = Math.max(0.008, peak * 0.05);
  let a = 0, b = d.length - 1;
  while (a < d.length && Math.abs(d[a]) < thr) a++;
  while (b > a && Math.abs(d[b]) < thr) b--;
  const sr = buf.sampleRate, s0 = Math.max(0, a - 0.02 * sr), s1 = Math.min(d.length, b + 0.12 * sr);
  return { start: s0 / sr, dur: Math.max(0.05, (s1 - s0) / sr), peak };
}

async function loadCustomSfx() {
  try { custom.list = await api("/api/sfx"); } catch (e) { custom.list = {}; }
  const next = {};
  await Promise.all(Object.entries(custom.list).map(async ([slot, m]) => {
    const old = custom.bufs[slot];
    if (old && old.url === m.url) { next[slot] = old; return; }
    try {
      const ab = await (await fetch(m.url)).arrayBuffer();
      const buf = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(ab);
      next[slot] = { url: m.url, buf, ...trimSilence(buf) };
    } catch (e) {
      next[slot] = { url: m.url, error: "浏览器无法解码这个音频文件" };
    }
  }));
  custom.bufs = next;
  if ($("#sfxList")) renderSfxList();
}

const hasCustom = slot => !!(custom.bufs[slot] && custom.bufs[slot].buf);

// 在时刻 t 播放某个槽位的录音，返回时长（秒）
function playCustom(ctx, t, slot, out) {
  const c = custom.bufs[slot];
  const src = ctx.createBufferSource();
  src.buffer = c.buf;
  const g = ctx.createGain();
  g.gain.value = c.peak > 0 ? Math.min(4, 0.85 / c.peak) : 1;   // 录音偏小声时自动放大
  src.connect(g).connect(out.vol || out);   // 不过软限幅，原声直出
  src.start(t, c.start, c.dur);
  return c.dur;
}

// 各槽位：有录音就放录音，否则放内置的合成音效
function sfxMove(ctx, t, out) { return hasCustom("move") ? playCustom(ctx, t, "move", out) : soundMove(ctx, t, out); }
function sfxCapture(ctx, t, out) { return hasCustom("capture") ? playCustom(ctx, t, "capture", out) : soundCapture(ctx, t, out); }
function sfxCheck(ctx, t, out) { return hasCustom("check_sfx") ? playCustom(ctx, t, "check_sfx", out) : soundCheck(ctx, t, out); }
function sfxMate(ctx, t, out) {   // 返回语音该在多久之后喊
  return hasCustom("mate_sfx") ? Math.min(1.2, playCustom(ctx, t, "mate_sfx", out) * 0.6) : soundMate(ctx, t, out);
}
// 语音：有录音放录音，否则用语音合成。force = 试听时不受“语音播报”开关限制
function voiceOut(ctx, t, slot, text, opts, force = false) {
  if (!force && (!prefs.voice || !sound.on || document.hidden)) return;
  const clipKey = { check_voice: "check", mate_voice: "mate", stale_voice: "stale" }[slot];
  if (hasCustom(slot)) playCustom(ctx, t, slot, sound.bus);
  else if (voiceClips.bufs[clipKey]) playVoiceClip(ctx, t, clipKey, sound.bus);
  else speak(text, { ...opts, delay: Math.max(0, (t - ctx.currentTime) * 1000) });
}

// ---------------------------------------------------------------- 音效试听 / 替换列表
const SFX = [
  { name: "落子", slot: "move", desc: "木棋子拍在木棋盘上，清脆的一声“啪”", ms: 400, sfx: sfxMove },
  { name: "吃子", slot: "capture", desc: "用力拍下去，更重更沉的一声“啪”", ms: 500, sfx: sfxCapture },
  { name: "将军", slot: "check_voice", desc: "喊一声“将军！”", ms: 1500, voice: ["将军", VOICE_CHECK] },
  { name: "绝杀", slot: "mate_voice", desc: "喊“一步绝杀！”（部分音色是“绝杀！”）", ms: 1800, voice: ["绝杀", VOICE_MATE] },
  { name: "困毙", slot: "stale_voice", desc: "无子可走判负时喊“困毙了！”", ms: 1500, voice: ["困毙", VOICE_MATE] },
];

function renderSfxList() {
  $("#sfxList").innerHTML = SFX.map((x, i) => {
    const c = x.slot && custom.list[x.slot], b = x.slot && custom.bufs[x.slot];
    const desc = c ? (b && b.error ? `⚠ ${b.error}` : `🎤 你的录音：${c.name}${b && b.buf ? ` · ${b.dur.toFixed(1)} 秒` : ""}`) : x.desc;
    const tools = x.slot ? `<button class="ico sfx-up" data-i="${i}" title="上传音频文件替换（mp3 / wav / m4a / ogg…，8 MB 以内）">⬆</button>
      <button class="ico sfx-rec" data-i="${i}" title="用麦克风直接录音替换（最长 6 秒，再点一次停止）">🎙</button>
      ${c ? `<button class="ico sfx-reset" data-i="${i}" title="删除录音，恢复默认">↺</button>` : ""}` : "";
    return `<div class="sfx-row${c ? " custom" : ""}"><span><b>${x.name}</b><small title="${desc}">${desc}</small></span>
      <span class="sfx-tools"><button class="btn small sfx-play" type="button" data-i="${i}">▶ 播放</button>${tools}</span></div>`;
  }).join("");
  const on = (cls, fn) => $("#sfxList").querySelectorAll(cls).forEach(b => b.onclick = () => fn(SFX[+b.dataset.i], b));
  on(".sfx-play", (x, b) => previewSfx(SFX.indexOf(x), b));
  on(".sfx-up", x => pickSfxFile(x));
  on(".sfx-rec", (x, b) => toggleRecord(x, b));
  on(".sfx-reset", async x => {
    if (!confirm(`删除你为「${x.name}」录的音，恢复默认？`)) return;
    await playPost("/api/sfx/delete", { slot: x.slot });
    await loadCustomSfx();
    toast(`「${x.name}」已恢复默认`);
  });
}

async function uploadSfx(x, blob, name) {
  const res = await fetch(`/api/sfx/upload?slot=${x.slot}&name=${encodeURIComponent(name)}`,
    { method: "POST", headers: { "Content-Type": blob.type || "application/octet-stream" }, body: blob }).then(r => r.json());
  if (res.error) { toast("上传失败：" + res.error); return; }
  await loadCustomSfx();
  const b = custom.bufs[x.slot];
  toast(b && b.error ? `文件已保存，但${b.error}，换个格式试试` : `「${x.name}」已换成你的录音，点 ▶ 试听`);
}

function pickSfxFile(x) {
  const inp = document.createElement("input");
  inp.type = "file"; inp.accept = "audio/*";
  inp.onchange = () => { const f = inp.files[0]; if (f) uploadSfx(x, f, f.name); };
  inp.click();
}

let rec = null;   // 正在进行的录音
async function toggleRecord(x, btn) {
  if (rec) { rec.mr.stop(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
    toast("这个浏览器不支持录音，请用 ⬆ 上传文件"); return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: true } });
  } catch (e) { toast("没有拿到麦克风权限，可以改用 ⬆ 上传文件"); return; }
  const mr = new MediaRecorder(stream), chunks = [], t0 = Date.now();
  mr.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  rec = { mr, timer: setInterval(() => {
    const sec = (Date.now() - t0) / 1000;
    btn.textContent = `■ ${sec.toFixed(1)}`;
    if (sec >= 6) mr.stop();
  }, 100) };
  btn.classList.add("recording");
  mr.onstop = async () => {
    clearInterval(rec.timer); rec = null;
    stream.getTracks().forEach(tr => tr.stop());
    btn.classList.remove("recording"); btn.textContent = "🎙";
    const type = (mr.mimeType || "audio/webm").split(";")[0];
    const blob = new Blob(chunks, { type });
    if (blob.size < 800) { toast("录音太短了，再试一次"); return; }
    await uploadSfx(x, blob, "录音" + (type.includes("mp4") ? ".m4a" : type.includes("ogg") ? ".ogg" : ".webm"));
  };
  mr.start();
  toast(`正在录「${x.name}」：说完再点一次 ■ 停止（最长 6 秒）`);
}

// 你主动点“播放”才出声；即使“落子声”开关关着也能试听
async function previewSfx(i, btn) {
  const x = SFX[i];
  const ctx = audioCtx();
  if (ctx && ctx.state !== "running") { try { await ctx.resume(); } catch (e) { /* 忽略 */ } }
  if (!ctx || ctx.state !== "running") { toast("浏览器还没允许出声，请再点一次"); return; }
  if (!sound.bus) sound.bus = makeBus(ctx);
  const t = ctx.currentTime + 0.02;
  let ms = x.ms;
  if (x.sfx) { const d = x.sfx(ctx, t, sound.bus); if (x.slot && hasCustom(x.slot)) ms = d * 1000 + 200; }
  if (x.voice) { voiceOut(ctx, t, x.slot, x.voice[0], x.voice[1], true); if (hasCustom(x.slot)) ms = custom.bufs[x.slot].dur * 1000 + 200; }
  if (x.move) {
    const was = sound.on; sound.on = true;
    playMoveSound(x.move, null);
    sound.on = was;
  }
  btn.textContent = "♪ 播放中"; btn.classList.add("playing");
  clearTimeout(btn._t);
  btn._t = setTimeout(() => { btn.textContent = "▶ 播放"; btn.classList.remove("playing"); }, ms);
}

// ---------------------------------------------------------------- 将军判断（你走棋时在本地立刻判断，不用等 AI）
const ORTH = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const HORSE = [[[2, 1], [1, 0]], [[2, -1], [1, 0]], [[-2, 1], [-1, 0]], [[-2, -1], [-1, 0]],
  [[1, 2], [0, 1]], [[-1, 2], [0, 1]], [[1, -2], [0, -1]], [[-1, -2], [0, -1]]];
function attacked(b, sq, by) {   // sq 是否被 by 方攻击（含将帅照面），与后端 xiangqi.is_attacked 一致
  const r = Math.floor(sq / 9), c = sq % 9, ib = (rr, cc) => rr >= 0 && rr < 10 && cc >= 0 && cc < 9;
  for (const [dr, dc] of ORTH) {
    let nr = r + dr, nc = c + dc, screen = false;
    while (ib(nr, nc)) {
      const q = b[nr * 9 + nc];
      if (q) {
        if (!screen) { if (q === by * 5 || (q === by * 1 && dc === 0)) return true; screen = true; }
        else { if (q === by * 6) return true; break; }
      }
      nr += dr; nc += dc;
    }
  }
  for (const [[dr, dc], [lr, lc]] of HORSE) {
    const hr = r - dr, hc = c - dc;
    if (ib(hr, hc) && b[hr * 9 + hc] === by * 4 && b[(hr + lr) * 9 + hc + lc] === 0) return true;
  }
  const fwd = by > 0 ? -1 : 1, pr = r - fwd;
  if (ib(pr, c) && b[pr * 9 + c] === by * 7) return true;
  const crossed = by > 0 ? r <= 4 : r >= 5;
  if (crossed) for (const dc of [-1, 1]) if (ib(r, c + dc) && b[r * 9 + c + dc] === by * 7) return true;
  return false;
}
function givesCheck(board, m) {
  const b = board.slice(), fr = Math.floor(m / 90), to = m % 90, p = b[fr];
  b[to] = p; b[fr] = 0;
  const side = p > 0 ? 1 : -1, k = b.indexOf(-side);
  return k >= 0 && attacked(b, k, side);
}

// 总线：所有声音先经过软限幅（tanh 曲线）再输出——小信号几乎不变，超出的部分被圆滑压住，不会爆音
function makeBus(ctx) {
  const n = 2048, curve = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    curve[i] = Math.tanh(2 * x) / Math.tanh(2);   // 输入 ±1 → 输出 ±1，0.3 以下基本线性
  }
  const pre = ctx.createGain();
  pre.gain.value = 0.5;                            // 曲线输入范围 ±1 对应信号 ±2
  const ws = ctx.createWaveShaper();
  ws.curve = curve;
  ws.oversample = "4x";
  const vol = ctx.createGain();                    // 音量（游戏设置里调）
  vol.gain.value = prefs.volume / 100;
  pre.connect(ws).connect(vol).connect(ctx.destination);
  pre.vol = vol;   // 人声走这里：只过音量，不过软限幅，保持原声干净
  if (ctx === sound.ctx) sound.vol = vol;
  // 不加混响（用户要求声音不要有回响）；各音效里的 out.reverb 判断会自动跳过
  return pre;
}

// 只在“此刻真的有一步棋落下”时调用：观战自动播放、你和 AI 的实际走子。
// g：这步所在的对局。若这步是终局的最后一手且以将死 / 困毙结束，就放“绝杀”。
function playMoveSound(mv, g = st.game) {
  if (!sound.on || !mv || document.hidden) return;
  const ctx = audioCtx();
  if (!ctx || ctx.state !== "running") return;   // 页面还没被点击过：浏览器不允许出声
  if (!sound.bus) sound.bus = makeBus(ctx);
  // 排队：AI 回棋往往只要零点几秒，紧跟在你的落子声后面会叠成一声（AI 吃子就像没声音），
  // 所以上一声还没放完时，这一声往后挪到它之后再响
  const now = ctx.currentTime + 0.01;
  const t = Math.min(Math.max(now, sound.nextAt || 0), now + 0.4);   // 最多往后挪 0.4 秒，连走很快时不越排越晚
  // 落子 / 吃子：有录音用录音，没有就用内置音效
  const dur = mv.cap ? sfxCapture(ctx, t, sound.bus) : sfxMove(ctx, t, sound.bus);
  sound.nextAt = t + Math.min(0.45, Math.max(0.25, dur || 0.3));
  const after = 0.12;
  const isLast = g && g.moves && g.moves.length && g.moves[g.moves.length - 1] === mv;
  const mate = mv.mate || (isLast && (g.reason === "将死" || g.reason === "困毙"));
  // 将军 / 绝杀 / 困毙：落子声之后只跟一句语音，不叠鼓、镲等一连串音效
  if (mate) {
    const stale = mv.mate === "困毙" || (!mv.mate && g.reason === "困毙");
    voiceOut(ctx, t + after, stale ? "stale_voice" : "mate_voice", stale ? "困毙" : "绝杀", VOICE_MATE);
  } else if (mv.chk) {
    voiceOut(ctx, t + after, "check_voice", "将军", VOICE_CHECK);
  }
}

// ---------------------------------------------------------------- 分页（列表放满一页就翻页，不出现滚动条）
const pages = {};
const remPx = () => parseFloat(getComputedStyle(document.documentElement).fontSize) || 15;

function renderPager(el, page, total, go) {
  if (total <= 1) { el.innerHTML = ""; return; }
  el.innerHTML = `<button ${page <= 0 ? "disabled" : ""} title="上一页">‹</button><span>${page + 1} / ${total}</span><button ${page >= total - 1 ? "disabled" : ""} title="下一页">›</button>`;
  el.children[0].onclick = () => go(page - 1);
  el.children[2].onclick = () => go(page + 1);
}

// items：每行的 HTML；先放一行量出行高，再算一页放几行
function paged(key, listEl, pagerEl, items, emptyHtml, rerender) {
  if (!items.length) { listEl.innerHTML = emptyHtml; pagerEl.innerHTML = ""; return; }
  listEl.innerHTML = items[0];
  const rowH = listEl.firstElementChild ? listEl.firstElementChild.getBoundingClientRect().height : 0;
  const cap = rowH > 0 ? Math.max(1, Math.floor((listEl.clientHeight + 1) / rowH)) : items.length;
  const total = Math.max(1, Math.ceil(items.length / cap));
  const page = Math.min(pages[key] || 0, total - 1);
  pages[key] = page;
  listEl.innerHTML = items.slice(page * cap, (page + 1) * cap).join("");
  renderPager(pagerEl, page, total, np => { pages[key] = np; rerender(); });
}

// 着法列表：每行两个回合（序号 红 黑 × 2），翻页跟随当前步
function renderMoveList() {
  const g = st.game, ml = $("#moveList");
  if (!g) { ml.innerHTML = ""; $("#movePager").innerHTML = ""; return; }
  const rounds = Math.ceil(g.moves.length / 2);
  const rowPx = 1.8 * remPx();
  const cap = Math.max(2, Math.floor((ml.clientHeight + 0.1 * remPx()) / rowPx) * 2);
  const total = Math.max(1, Math.ceil(rounds / cap));
  if (st.moveFollow !== false) pages.move = Math.floor(Math.max(0, Math.ceil(st.ply / 2) - 1) / cap);
  const page = Math.min(pages.move || 0, total - 1);
  pages.move = page;
  const cell = ply => {
    const mv = g.moves[ply - 1];
    if (!mv) return '<div class="mv empty"></div>';
    return `<div class="mv${mv.cap ? " cap" : ""}${ply === st.ply ? " cur" : ""}" data-ply="${ply}">${mv.n}</div>`;
  };
  let html = "";
  for (let r = page * cap; r < Math.min(rounds, (page + 1) * cap); r++) html += `<div class="no">${r + 1}</div>${cell(2 * r + 1)}${cell(2 * r + 2)}`;
  ml.innerHTML = html;
  renderPager($("#movePager"), page, total, np => { pages.move = np; st.moveFollow = false; renderMoveList(); });
}

// ---------------------------------------------------------------- 对局加载与回放
async function loadGame(id, startPly = 0) {
  const g = await api(`/api/game/${id}`);
  if (!g || g.error) return;
  setGame(g, startPly);
}

function setGame(g, startPly = 0) {
  st.game = g;
  const b = parseFen(INIT_FEN);
  st.positions = [b.slice()];
  for (const mv of g.moves) {
    const fr = Math.floor(mv.m / 90), to = mv.m % 90;
    b[to] = b[fr]; b[fr] = 0;
    st.positions.push(b.slice());
  }
  st.ply = Math.min(startPly, g.moves.length);
  st.endAt = 0;
  renderGameMeta();
  renderPly();
  renderGameList();
}

function setPly(p, withSound = false) {
  if (!st.game) return;
  const prev = st.ply;
  st.ply = Math.max(0, Math.min(p, st.game.moves.length));
  if (withSound && st.ply === prev + 1) playMoveSound(st.game.moves[st.ply - 1]);
  renderPly();
}

function tick(now) {
  requestAnimationFrame(tick);
  // 跟随实时对局：AI 想完一步就立刻显示，不按回放速度排队
  if (st.mode === "watch" && st.playing && st.follow && st.game && st.game.id === "live" && st.ply < st.game.moves.length) {
    const n = st.game.moves.length;
    st.ply = n - 1;
    setPly(n, true);          // 一下子来了好几步时只跳到最新，只响最后一声
    st.lastTick = now;
    return;
  }
  if (st.mode !== "watch" || !st.playing || !st.game || now - st.lastTick < st.speed) return;
  st.lastTick = now;
  if (st.ply < st.game.moves.length) { st.endAt = 0; setPly(st.ply + 1, true); return; }
  if (st.game.id === "live" && !st.game.discarded) return;   // 实时对局：等新的着法
  // 一盘放完：跟随模式下切到最新对局，否则停住
  if (now - (st.endAt || (st.endAt = now)) < 2500) return;
  st.endAt = 0;
  if (st.paused) { st.playing = false; syncPlayBtn(); return; }   // 训练暂停：手动回放完这盘就停
  if (!st.follow) return;
  if (st.live && st.live.gid !== st.game.gid) setGame(st.live, 0);
  else if (!st.live && st.games.length && st.games[0].id !== st.game.id) loadGame(st.games[0].id);
}

// 跟随实时对局（MCTS 模式下 worker 0 的第一盘棋）
async function followLive() {
  const live = await api("/api/live");
  st.live = live;
  if (!live || !st.follow) return;
  const g = st.game;
  if (!g) {
    if (!live.discarded) setGame(live, st.paused ? live.moves.length : 0);   // 作废的半局不展示，改由轮询加载最近一盘完整对局
  }
  else if (g.gid === live.gid) {
    if (live.moves.length > g.moves.length || (live.discarded && !g.discarded)) setGame(live, st.ply);
  }
  else if (g.id === "live") {
    // 正在看的实时对局已经结束：换成完整的终局记录，继续播完
    const fin = st.games.find(x => x.gid === g.gid);
    if (fin) loadGame(fin.id, st.ply);
  }
}

// ---------------------------------------------------------------- 右侧：本局分析
const resultText = (w, reason, discarded, g) => discarded ? "已作废（训练暂停）" : w == null ? "进行中"
  : w === 0 ? `和棋（${reason}）` : `${sideName(g, w)}胜（${w === RED ? "红" : "黑"}·${reason}）`;

function renderGameMeta() {
  const g = st.game;
  $("#gameTitle").innerHTML = `${g.id === "live" ? "🔴 实时" : g.id === "play" ? "🎮" : g.online ? "🌐" : "#" + g.id} · 第 ${g.iter} ${g.online ? "盘" : "轮"} · ${g.label === "selfplay" ? "自我对弈" : g.label}
    · 红：${sideName(g, RED)} vs 黑：${sideName(g, BLACK)} · <span class="${g.winner === 1 ? "res-red" : g.winner === -1 ? "res-black" : "res-draw"}">${resultText(g.winner, g.reason, g.discarded, g)}</span> · ${g.plies} 步`;
  $("#infoText").textContent = `${g.id === "live" ? "🔴 实时对局" : g.id === "play" ? "🎮 人机对弈" : g.online ? "🌐 联机对局" : "#" + g.id + " " + (g.label === "selfplay" ? "自我对弈" : g.label)}`
    + ` · 第 ${g.iter} ${g.online ? "盘" : "轮"} · ${resultText(g.winner, g.reason, g.discarded, g)} · 共 ${g.plies} 步`;
  st.moveFollow = true;
  // 本局曲线：红方视角的价值评估 + 子力差
  const evalPts = g.moves.map((mv, i) => mv.v == null ? null : (mv.s === RED ? mv.v : -mv.v));
  charts.game.data.labels = g.moves.map((_, i) => i + 1);
  charts.game.data.datasets[0].data = evalPts;
  charts.game.data.datasets[1].data = g.moves.map(mv => mv.mat);
  charts.game.data.datasets[2].data = g.moves.map(mv => mv.z == null ? null : (mv.s === RED ? mv.z : -mv.z));
  charts.game.update("none");
}

function renderPly() {
  drawPosition();
  const g = st.game;
  if (!g) return;
  $("#plyLabel").textContent = `第 ${st.ply} / ${g.moves.length} 步`;
  st.moveFollow = true;
  renderMoveList();
  // 当前着法卡片：上一步走了什么 + 下一步的候选
  const prev = g.moves[st.ply - 1], next = g.moves[st.ply];
  let html = "";
  if (prev) {
    const who = sideName(g, prev.s);
    const sg = v => (v >= 0 ? "+" : "") + v.toFixed(2);
    if (prev.sims) {
      html += `<div class="row"><span class="big">${who}：${prev.n}</span>
        <span title="推演：先列出所有能走的棋，网络凭直觉给每步打分；然后在脑子里推演 N 轮——每轮挑一步、设想对手和自己接下来几步、再判断局面好坏；推演次数最多的那步就是最终走法。">推演 ${prev.sims} 轮 · 选中 ${pct(prev.p)} 轮 · 网络直觉 ${pct(prev.pr)} · 合法着法 ${prev.nl} 种</span></div>
        <div class="hint" style="margin:2px 0 0">走前判断：推演后评估 <b>${sg(prev.v)}</b> · 网络直觉评估 ${sg(prev.nv)}
        ${prev.z != null ? ` · 事后复盘 <b>${sg(prev.z)}</b>` : ""}（${who}的视角，+1 = 必胜）</div>`;
    } else {
      html += `<div class="row"><span class="big">${who}：${prev.n}</span>
        <span>${prev.p != null ? `选中概率 ${pct(prev.p)}` : g.online ? (st.play && prev.s === st.play.side ? "你走的棋" : "对方走的棋") : prev.human ? "你走的棋" : "随机走子"}${prev.nl != null ? ` · 合法着法 ${prev.nl} 种` : ""}</span></div>`;
      if (prev.v != null) html += `<div class="hint" style="margin:2px 0 0">走前自评：${sg(prev.v)}（${who}的价值网络打分，正数=看好自己）</div>`;
    }
  } else html += `<div class="big">开局</div>`;
  if (next && next.c) {
    const mc = next.sims != null;
    html += `<div class="sub-title" style="margin-top:8px">${sideName(g, next.s)} 下一步候选（${mc ? "条形 = 推演中被选的比例，右侧 = 网络直觉" : "策略网络概率"}）</div>`.replace('<div class="sub-title"', '<div class="sub-title" title="推演：先列出所有能走的棋，网络凭直觉给每步打分；然后在脑子里推演 N 轮——每轮挑一步、设想对手和自己接下来几步、再判断局面好坏；推演次数最多的那步就是最终走法。"');
    for (const [m, n, p, pr] of next.c) {
      html += `<div class="cand ${m === next.m ? "chosen" : ""}"><span>${n}${m === next.m ? " ✓" : ""}</span>
        <span class="bar"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span class="pct">${(p * 100).toFixed(1)}%</span>
        <span class="pct prior">${pr != null ? "直觉 " + (pr * 100).toFixed(1) + "%" : ""}</span></div>`;
    }
  } else if (next) html += `<div class="hint" style="margin-top:6px">下一步由随机走子方走出</div>`;
  $("#moveCard").innerHTML = html;
  charts.game.options.plugins.cursor.ply = st.ply;
  charts.game.update("none");
  renderPlayers();
}

// ---------------------------------------------------------------- 玩家卡片
function eloOf(key) {
  const r = st.elo && st.elo.ratings;
  return r && r.length > 1 ? r[r.length - 1][key] : null;
}
function renderPlayers() {
  if (st.mode === "online") return renderOnlinePlayers();
  const h = st.metrics;
  const lastN = h.slice(-10);
  const avg = k => lastN.length ? lastN.reduce((s, x) => s + x[k], 0) / lastN.length : null;
  const ev = [...h].reverse().find(x => x.eval);
  const side = st.game && st.game.moves[st.ply] ? st.game.moves[st.ply].s : null;
  for (const [id, sd, key, nm, ch, cls] of [["#cardRed", RED, "red", "AI 棋手 A · 执红", "帥", "red"], ["#cardBlack", BLACK, "black", "AI 棋手 B · 执黑", "將", "black"]]) {
    const last = h.length ? h[h.length - 1][key] : null;
    const prev = st.game && st.ply > 0 ? [...st.game.moves.slice(0, st.ply)].reverse().find(m => m.s === sd && m.v != null) : null;
    $(id).className = "player" + (side === sd ? " to-move" : "");
    const you = st.mode === "play" && st.play && st.play.human_side === sd;
    $(id).innerHTML = `<div class="avatar ${cls}">${ch}</div>
      <div><div class="name">${you ? "你（执" + (sd === RED ? "红" : "黑") + "）" : nm}${st.mode === "play" && !you ? " · 对手" : ""}</div><div class="meta">${last ? `熵 ${last.entropy.toFixed(2)} · 价值损失 ${last.value_loss.toFixed(3)}` : "尚未训练"}</div></div>
      <div class="nums" style="${you ? "visibility:hidden" : ""}">
        <div><b>${pct(avg(key + "_win"))}</b><span>近10轮胜率</span></div>
        ${eloOf(key) != null ? `<div><b>${Math.round(eloOf(key))}</b><span>Elo</span></div>`
          : `<div><b>${ev ? pct(ev.eval[key].score) : "—"}</b><span>对随机得分</span></div>`}
        <div><b>${prev ? (prev.v >= 0 ? "+" : "") + prev.v.toFixed(2) : "—"}</b><span>本局自评</span></div>
      </div>`;
  }
}

// ---------------------------------------------------------------- 图表
const charts = {};
const cursorPlugin = {
  id: "cursor",
  afterDatasetsDraw(chart, args, opts) {
    if (!opts.ply) return;
    const x = chart.scales.x.getPixelForValue(opts.ply - 1);
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save(); ctx.strokeStyle = C_ORANGE; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke(); ctx.restore();
  },
};

function lineChart(id, datasets, extra = {}) {
  return new Chart($(id), {
    type: "line",
    data: { labels: [], datasets: datasets.map(d => ({ pointRadius: 0, borderWidth: 2, tension: 0.25, spanGaps: true, ...d })) },
    options: {
      animation: false, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { boxWidth: 10, boxHeight: 8, padding: 5, font: {} } }, ...(extra.plugins || {}) },
      scales: { x: { ticks: { maxTicksLimit: 8, font: {} } }, y: { ticks: { font: {} } }, ...(extra.scales || {}) },
    },
  });
}

function initCharts() {
  Chart.register(cursorPlugin);
  Chart.defaults.color = "#6b5235";
  Chart.defaults.borderColor = "rgba(122, 97, 66, .22)";
  const rootPx = parseFloat(getComputedStyle(document.documentElement).fontSize) || 15;
  Chart.defaults.font.size = Math.round(rootPx * 0.75);
  charts.game = lineChart("#chGame", [
    { label: "走棋时评估（红方 / A 视角）", borderColor: C_RED, backgroundColor: C_RED, yAxisID: "y" },
    { label: "子力差（红 − 黑）", borderColor: C_BLUE, backgroundColor: C_BLUE, yAxisID: "y1", borderDash: [5, 3], stepped: true, tension: 0 },
    { label: "事后复盘价值", borderColor: "#2a9d5c", backgroundColor: "#2a9d5c", yAxisID: "y", borderWidth: 2.5 },
  ], { plugins: { cursor: { ply: 0 } }, scales: { y1: { position: "right", grid: { display: false }, ticks: { font: {} } } } });
  charts.elo = lineChart("#chElo", [
    { label: "AI 棋手 A（红）", borderColor: C_RED, backgroundColor: C_RED, pointRadius: 3, tension: 0 },
    { label: "AI 棋手 B（黑）", borderColor: C_BLACK, backgroundColor: C_BLACK, pointRadius: 3, pointStyle: "rectRot", borderDash: DASH_B, tension: 0 },
    { label: "红上界", borderColor: "transparent", pointRadius: 0, fill: false },
    { label: "红下界", borderColor: "transparent", backgroundColor: C_RED + "22", pointRadius: 0, fill: "-1" },
    { label: "黑上界", borderColor: "transparent", pointRadius: 0, fill: false },
    { label: "黑下界", borderColor: "transparent", backgroundColor: C_BLACK + "22", pointRadius: 0, fill: "-1" },
  ], { plugins: { legend: { labels: { boxWidth: 12, font: {}, filter: i => i.datasetIndex < 2 } } },
       scales: { x: { type: "linear", title: { display: true, text: "训练轮次", font: {} }, ticks: { maxTicksLimit: 8, font: {} } } } });
  charts.result = lineChart("#chResult", [
    { label: "A 胜（红）", borderColor: C_RED, backgroundColor: C_RED + "55", fill: "origin" },
    { label: "B 胜（黑）", borderColor: C_BLACK, backgroundColor: C_BLACK + "55", borderDash: DASH_B, fill: "-1" },
    { label: "和棋", borderColor: C_DRAW, backgroundColor: C_DRAW + "55", fill: "-1" },
  ], { scales: { y: { stacked: true, min: 0, max: 1, ticks: { callback: v => v * 100 + "%" } } } });
  charts.eval = lineChart("#chEval", [
    { label: "AI 棋手 A", borderColor: C_RED, pointRadius: 2 },
    { label: "AI 棋手 B", borderColor: C_BLACK, pointRadius: 2, pointStyle: "rectRot", borderDash: DASH_B },
  ], { scales: { y: { min: 0, max: 1, ticks: { callback: v => v * 100 + "%" } } } });
  charts.ent = lineChart("#chEnt", [{ label: "A（红）", borderColor: C_RED }, { label: "B（黑）", borderColor: C_BLACK, borderDash: DASH_B }]);
  charts.agree = lineChart("#chAgree", [
    { label: "A（红）", borderColor: C_RED }, { label: "B（黑）", borderColor: C_BLACK, borderDash: DASH_B },
    { label: "A 猜中对手", borderColor: C_RED, borderDash: [4, 3], borderWidth: 1.5 },
    { label: "B 猜中对手", borderColor: C_BLACK, borderDash: [2, 3], borderWidth: 1.5 },
  ], { scales: { y: { min: 0, max: 1, ticks: { callback: v => v * 100 + "%" } } } });
  charts.vl = lineChart("#chVL", [{ label: "A（红）", borderColor: C_RED }, { label: "B（黑）", borderColor: C_BLACK, borderDash: DASH_B }]);
  charts.len = lineChart("#chLen", [
    { label: "平均步数", borderColor: C_BLUE, yAxisID: "y" },
    { label: "吃子次数/盘", borderColor: C_ORANGE, yAxisID: "y1" },
  ], { scales: { y1: { position: "right", grid: { display: false } } } });
  charts.reason = new Chart($("#chReason"), {
    type: "bar", data: { labels: [], datasets: END_REASONS.map((r, i) => ({
      label: r, data: [], backgroundColor: [C_RED, C_ORANGE, "#8e5ea2", C_DRAW, "#d9cbb5", "#9fb7c9"][i], stack: "s" })) },
    options: { animation: false, maintainAspectRatio: false, plugins: { legend: { labels: { boxWidth: 12, font: {} } } },
      scales: { x: { stacked: true, ticks: { maxTicksLimit: 8 } }, y: { stacked: true, max: 1, ticks: { callback: v => v * 100 + "%" } } } },
  });
}

const smooth = (arr, w = 10) => arr.map((_, i) => {
  const s = arr.slice(Math.max(0, i - w + 1), i + 1).filter(v => v != null);
  return s.length ? s.reduce((a, b) => a + b, 0) / s.length : null;
});

function renderCurves() {
  const h = st.metrics;
  const labels = h.map(x => x.iter);
  const set = (c, ...series) => { c.data.labels = labels; series.forEach((s, i) => c.data.datasets[i].data = s); c.update("none"); };
  set(charts.result, smooth(h.map(x => x.red_win)), smooth(h.map(x => x.black_win)), smooth(h.map(x => x.draw)));
  set(charts.eval, h.map(x => x.eval ? x.eval.red.score : null), h.map(x => x.eval ? x.eval.black.score : null));
  set(charts.ent, smooth(h.map(x => x.red.entropy), 3), smooth(h.map(x => x.black.entropy), 3));
  set(charts.agree, smooth(h.map(x => x.red.agree ?? null), 3), smooth(h.map(x => x.black.agree ?? null), 3),
    smooth(h.map(x => x.red.opp_agree ?? null), 3), smooth(h.map(x => x.black.opp_agree ?? null), 3));
  set(charts.vl, smooth(h.map(x => x.red.value_loss), 3), smooth(h.map(x => x.black.value_loss), 3));
  set(charts.len, smooth(h.map(x => x.avg_len), 5), smooth(h.map(x => x.captures), 5));
  // 终局方式：每 5 轮合并一组
  const groups = [];
  for (let i = 0; i < h.length; i += 5) groups.push(h.slice(i, i + 5));
  charts.reason.data.labels = groups.map(g => g[0].iter);
  END_REASONS.forEach((r, k) => {
    charts.reason.data.datasets[k].data = groups.map(g => {
      const tot = g.reduce((s, x) => s + Object.values(x.reasons).reduce((a, b) => a + b, 0), 0);
      return g.reduce((s, x) => s + (x.reasons[r] || 0), 0) / tot;
    });
  });
  charts.reason.update("none");
}

async function refreshElo() {
  const e = await api("/api/elo");
  if (!e) return;
  st.elo = e;
  const r = e.ratings;
  const pt = (k, f) => r.map(x => ({ x: x.iter, y: f(x) }));
  const ds = charts.elo.data.datasets;
  ds[0].data = pt(0, x => x.red); ds[1].data = pt(0, x => x.black);
  ds[2].data = pt(0, x => x.red + x.red_err); ds[3].data = pt(0, x => x.red - x.red_err);
  ds[4].data = pt(0, x => x.black + x.black_err); ds[5].data = pt(0, x => x.black - x.black_err);
  charts.elo.update("none");
  const last = r[r.length - 1];
  $("#eloHint").textContent = r.length > 1 ? `A ${Math.round(last.red)} · B ${Math.round(last.black)}` : (e.pending ? "测试中…" : "");
  $("#eloHint").title = r.length > 1
    ? `第 ${last.iter} 轮：A ${Math.round(last.red)} ± ${Math.round(last.red_err)}，B ${Math.round(last.black)} ± ${Math.round(last.black_err)}；红方先手优势 ${Math.round(e.adv)}` : "";
  renderEloPanel();
  renderOppSelect();
}

function renderEloPanel() {
  const e = st.elo;
  if (!e) return;
  $("#eloInfo").textContent = `快照 ${e.snapshots.length} 个 · 排队中的对战 ${e.pending} 组 · 先手优势 ${Math.round(e.adv)}`;
  const items = e.matches.map(m => {
    const s = m.a_score, cls = s > 0.55 ? "up" : s < 0.45 ? "down" : "";
    const rec = x => `${x.red_win}胜${x.draw}和${x.black_win}负`;
    return `<div class="match"><span>第 <b>${m.a}</b> 轮 vs 第 ${m.b} 轮</span><b class="${cls}">得分 ${(s * 100).toFixed(0)}%</b>
      <span class="det">新 A 对旧 B ${rec(m.a_red)} · 旧 A 对新 B ${rec(m.b_red)} · 均 ${Math.round((m.a_red.avg_plies + m.b_red.avg_plies) / 2)} 步 · ${Math.round(m.seconds)} 秒</span></div>`;
  });
  paged("elo", $("#eloMatches"), $("#eloPager"), items, '<p class="hint">还没有天梯对局。</p>', renderEloPanel);
}

function renderOppSelect() {
  const sel = $("#playOpp"), cur = sel.value;
  const snaps = (st.elo && st.elo.snapshots) || [];
  sel.innerHTML = '<option value="current">当前网络（最新）</option>' + snaps.slice().reverse().map(s =>
    `<option value="${s.iter}">第 ${s.iter} 轮${s.iter === 0 ? "（随机初始）" : ""}${s.red != null ? `　A ${s.red} / B ${s.black}` : ""}</option>`).join("");
  if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
  syncTrainBox();
}

function syncTrainBox() {
  const hist = $("#playOpp").value !== "current";
  $("#playTrain").disabled = hist;
  if (hist) $("#playTrain").checked = false;
  $("#trainHint").textContent = hist
    ? "和历史版本下的棋不计入训练（旧网络的着法不该拿来教新网络）。"
    : "和你同色的 AI 棋手会把你的着法当“示范”来学；你的对手学习这盘的胜负，并学着预测你的走法。";
}

// 棋谱页顶部：开局偏好的两行摘要（原来的“开局”页并到了这里）
async function renderOpening() {
  let o;
  try { o = await api("/api/opening"); } catch (e) { return; }
  const top = rows => rows.slice(0, 3).map(([n, f]) => `<b>${n}</b> ${(f * 100).toFixed(0)}%`).join(" · ") || "暂无";
  $("#openSummary").innerHTML = `<div><span>A 常用首着</span>${top(o.red)}</div><div><span>B 常用应着</span>${top(o.black)}</div>`;
}

function renderGameList() {
  const items = st.games.map(g => `<div class="g ${st.game && st.game.id === g.id ? "cur" : ""}" data-id="${g.id}">
    <span>#${g.id}</span><span>第 ${g.iter} 轮</span><span class="tag">${g.label === "selfplay" ? "自我对弈" : g.label}</span>
    <span class="${g.winner === 1 ? "res-red" : g.winner === -1 ? "res-black" : "res-draw"}">${resultText(g.winner, g.reason, false, g)}</span><span>${g.plies}步</span></div>`);
  paged("games", $("#gameList"), $("#gamePager"), items, '<p class="hint">还没有对局。点左侧「开始训练」。</p>', renderGameList);
}

function renderStatus() {
  const s = st.status;
  if (!s) return;
  $("#btnRun").textContent = s.running ? "⏸ 暂停训练" : "▶ 开始训练";
  const mc = s.algo === "mcts";
  const plan = !s.running ? "—" : !s.auto_stop ? "一直训练"
    : s.auto_stop.iter ? `到第 ${s.auto_stop.iter} 轮` : new Date(s.auto_stop.time * 1000).toLocaleTimeString().slice(0, -3) + " 停";
  // 侧栏只放最关键的几项
  const rows = [["状态", s.phase], ["训练轮次", s.iteration], ["累计对局", s.games.toLocaleString()],
    ["走子速度", s.plies_per_sec ? Math.round(s.plies_per_sec) + " 步/秒" : "—"],
    ...(mc ? [["每步推演", s.sims + " 轮"], ["下次训练", `${s.new_positions}/${s.cfg.train_every}`]] : []),
    ["训练计划", plan], ["最近存档", s.last_save ? new Date(s.last_save * 1000).toLocaleTimeString() : "—"]];
  // 其余放到「控制 → 系统」
  const sys = [["模式", mc ? "MCTS 推演" : "PPO 无推演"], ["累计步数", s.plies.toLocaleString()],
    ...(mc ? [["对弈进程", s.workers + " 个"], ["回放池", s.buffer.toLocaleString() + " 个局面"], ["回顾 λ", s.cfg.td_lambda],
              ["模型快照", s.snapshots_n + " 个"], ["对局存档", s.archive_mb + " MB"], ["人机对局", (s.human_games || 0) + " 盘"]]
           : [["每轮耗时", s.iter_sec ? s.iter_sec.toFixed(1) + " 秒" : "—"], ["每轮并行", s.cfg.n_envs + " 盘"]]),
    ["网络参数", (s.params / 1e6).toFixed(2) + " M × 2"], ["设备", s.device]];
  $("#sysInfo").innerHTML = sys.map(([k, v]) => `<span class="hint">${k}</span><b>${v}</b>`).join("");
  if ($("#archiveInfo") && mc) $("#archiveInfo").innerHTML =
    `模型快照 ${s.snapshots_n} 个（每 ${s.cfg.elo_every} 轮一份，永久保留，runs/az/elo/）<br>对局存档 ${s.archive_mb} MB（每盘棋都保存，runs/az/archive/）`;
  $("#statBlock").innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><b>${v}</b>`).join("");
}

// ---------------------------------------------------------------- 轮询
// 训练暂停时：棋盘不再自动播放，停在终局局面，并明确标出“训练已暂停”
function syncPaused(paused) {
  if (paused === st.paused) return;
  st.paused = paused;
  if (st.mode === "watch" && st.view === "train") {
    if (paused) {
      st.playing = false;
      if (st.game) setPly(st.game.moves.length);
    } else {
      st.playing = true;
      st.follow = true; $("#follow").checked = true;
    }
    syncPlayBtn();
  }
  renderPausedBadge();
}

function renderPausedBadge() {
  const overlay = $("#trainOverlay").style.display !== "none";
  const b = $("#pausedBadge");
  // 提示放在棋盘下方的信息行里，不遮挡棋盘
  if (st.view === "analyze" && st.mode === "watch") {
    b.textContent = "📊 分析模式";
    b.title = "在右侧「对局」里选一盘棋，用 ◀ ▶ 或键盘左右键逐步查看";
    b.style.display = "";
  } else {
    b.textContent = "⏸ 训练已暂停";
    b.title = "棋盘上是最近一盘的终局，可点 ▶ 手动回放";
    b.style.display = st.paused && st.mode === "watch" && st.view === "train" && !overlay ? "" : "none";
  }
}

async function poll() {
  try {
    const since = st.metrics.length ? st.metrics[st.metrics.length - 1].iter : 0;
    const [status, rows, games] = await Promise.all([api("/api/status"), api(`/api/metrics?since=${since}`), api("/api/games")]);
    st.status = status;
    syncPaused(!status.running);
    if (status.iteration < since) { st.metrics = []; }
    st.metrics.push(...rows);
    st.games = games;
    renderStatus();
    if (rows.length) { renderCurves(); renderPlayers(); }
    renderGameList();
    if (status.algo === "mcts" && st.mode === "watch") await followLive();
    else st.live = null;
    if (!st.game && games.length && st.mode === "watch") loadGame(games[0].id, st.paused ? Infinity : 0);
    if ($("#tab-control").classList.contains("active")) renderEvents();
  } catch (e) { $("#statBlock").innerHTML = '<span class="k">状态</span><b>服务未连接</b>'; }
}

// ---------------------------------------------------------------- 赢棋：草书“胜”盖住棋盘
// “弃局”是旧存档里认输的写法
const WIN_SEAL = { "认输": "对手认输", "弃局": "对手认输", "将死": "一步绝杀", "困毙": "困毙取胜", "议和": "" };
function showVictory(reason, sub) {
  $("#vSeal").textContent = WIN_SEAL[reason] || reason || "获胜";
  $("#vSub").textContent = sub || "";
  const v = $("#victory");
  v.style.display = "none"; void v.offsetWidth;    // 重新触发动画
  v.style.display = "";
}
function hideVictory() { $("#victory").style.display = "none"; }

// ---------------------------------------------------------------- 人机对弈
function applyPlayState(ps, aiJustMoved = false) {
  if (ps.error) toast(ps.error);
  if (!ps.active) return;
  const prev = st.play;
  if (prev && prev.game && prev.game.gid === ps.game.gid && !prev.finished && ps.finished && ps.winner === ps.human_side) {
    showVictory(ps.reason, (ps.reason === "认输" || ps.reason === "弃局") ? "AI 认输了" : `你执${ps.human_side === RED ? "红" : "黑"}战胜了 ${AI_NAME[-ps.human_side]}`);
  }
  if (!ps.finished) hideVictory();
  st.play = ps;
  st.sel = null;
  setGame(ps.game, ps.game.moves.length);
  const mv = ps.game.moves;
  // 只有 AI 刚刚真正走了一步才出声（继续旧对局、悔棋、认输、调强度都不出声）
  if (aiJustMoved && mv.length && !mv[mv.length - 1].human) playMoveSound(mv[mv.length - 1]);
  renderPlayPanel();
}

// ---------------------------------------------------------------- 主界面
function showHome() {
  if (st.thinking) return;
  closeTrainSetup();
  if (st.mode !== "watch") leavePlay();      // 没下完的人机对局保留在服务器上
  st.view = "home";
  st.playing = false; syncPlayBtn();
  closeSettings();
  $("#home").style.display = "";
}

function hideHome(view) {
  st.view = view;
  $("#home").style.display = "none";
}

// 训练 AI 棋手：进入训练观战；暂停中就弹出“开始训练”设置
function enterTrainView() {
  hideHome("train");
  if (st.mode !== "watch") leavePlay();
  document.querySelector('.tabs button[data-tab="analysis"]').click();
  st.follow = true; $("#follow").checked = true;
  st.playing = !st.paused; syncPlayBtn();
  if (st.paused && st.game) setPly(st.game.moves.length);
  renderPausedBadge();
  if (st.status && !st.status.running) openTrainSetup();
}

// 和 AI 下棋：清空棋盘、弹出对局设置
function enterPlayView() {
  hideHome("play");
  openSetup();
}

// 分析 AI 棋路：不跟随实时对局、不自动播放，打开对局列表，从最近一盘的开局开始逐步看
function enterAnalyzeView() {
  hideHome("analyze");
  if (st.mode !== "watch") leavePlay();
  st.follow = false; $("#follow").checked = false;
  st.playing = false; syncPlayBtn();
  document.querySelector('.tabs button[data-tab="games"]').click();
  const latest = st.games.find(g => g.label !== "人机对弈") || st.games[0];
  if (latest) loadGame(latest.id, 0);
  renderPausedBadge();
}

// ---------------------------------------------------------------- 开始训练：设置弹层
function secPerIter() {   // 最近 10 轮的平均每轮耗时（秒）
  const xs = st.metrics.slice(-10).map(x => x.iter_sec).filter(v => v > 0 && v < 3600);
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}

function updateDurHints() {
  const spi = secPerIter();
  const n = +$("#durIters").value || 0, m = +$("#durMinutes").value || 0;
  $("#durItersHint").textContent = spi ? `按最近速度约 ${Math.max(1, Math.round(n * spi / 60))} 分钟 · 到点自动暂停并存档` : "到点自动暂停并存档";
  $("#durMinutesHint").textContent = spi ? `按最近速度约 ${Math.max(0, Math.round(m * 60 / spi))} 轮 · 到点自动暂停并存档` : "到点自动暂停并存档";
}

function fillSelect(sel, values, current, fmt) {
  const vals = [...new Set([...values, current])].sort((a, b) => a - b);
  sel.innerHTML = vals.map(v => `<option value="${v}" ${v === current ? "selected" : ""}>${fmt(v)}</option>`).join("");
}

function openTrainSetup() {
  const s = st.status;
  if (!s) return;
  st.view = "train";
  $("#home").style.display = "none";
  // 先回到训练页面：退出人机对弈 / 对局设置，切到「分析」页
  st.keptHumanGame = st.mode === "play" && st.play && !st.play.finished;
  if (st.mode !== "watch") leavePlay();
  document.querySelector('.tabs button[data-tab="analysis"]').click();
  const elo = s.elo ? ` · Elo：A ${Math.round(s.elo.red)} / B ${Math.round(s.elo.black)}` : "";
  $("#trainNow").textContent = `当前进度：第 ${s.iteration} 轮 · 已下 ${s.games.toLocaleString()} 盘${elo}`;
  const lp = s.live_params;
  $("#trainParams").style.display = lp ? "" : "none";
  if (lp) {
    $("#learnA").checked = !lp.freeze_red.value;
    $("#learnB").checked = !lp.freeze_black.value;
    const sims = lp.sims.value;
    const opts = [...new Set([32, 64, 128, 256, sims])].sort((a, b) => a - b);
    $("#trainSimsSeg").style.gridTemplateColumns = `repeat(${opts.length}, 1fr)`;
    $("#trainSimsSeg").innerHTML = opts.map(v => `<label><input type="radio" name="tsims" value="${v}" ${v === sims ? "checked" : ""}>
      <span>${v}<small>${v <= 32 ? "快" : v <= 64 ? "默认" : v <= 128 ? "更强" : "很慢"}</small></span></label>`).join("");
    fillSelect($("#trainLr"), [0.0003, 0.001, 0.003], lp.lr.value, v => v + (v === 0.001 ? "（默认）" : ""));
    fillSelect($("#trainLambda"), [0.8, 0.9, 0.95, 1], lp.td_lambda.value,
      v => v + (v === 1 ? "（只看最终胜负）" : v === 0.9 ? "（默认）" : ""));
  }
  updateDurHints();
  $("#trainOverlay").style.display = "";
  renderPausedBadge();
}

function closeTrainSetup() { $("#trainOverlay").style.display = "none"; renderPausedBadge(); }

async function confirmTrain() {
  const s = st.status, lp = s.live_params;
  const btn = $("#btnConfirmTrain");
  btn.disabled = true;
  try {
    if (lp) {   // 只提交改动过的参数
      const want = {
        freeze_red: !$("#learnA").checked, freeze_black: !$("#learnB").checked,
        sims: +document.querySelector("input[name=tsims]:checked").value,
        lr: +$("#trainLr").value, td_lambda: +$("#trainLambda").value,
      };
      const changes = Object.fromEntries(Object.entries(want).filter(([k, v]) => lp[k].value !== v));
      if (Object.keys(changes).length) await playPost("/api/config", changes);
    }
    const dur = document.querySelector("input[name=dur]:checked").value;
    const amount = dur === "iters" ? +$("#durIters").value : dur === "minutes" ? +$("#durMinutes").value : null;
    st.status = await playPost("/api/control", { action: "start", duration: dur, amount });
  } finally { btn.disabled = false; }
  closeTrainSetup();
  renderStatus();
  // 跟随实时对局
  st.follow = true; $("#follow").checked = true;
  st.playing = true; syncPlayBtn();
  syncPaused(false);
  const plan = st.status.auto_stop ? `，${st.status.auto_stop.desc}` : "，一直训练直到你暂停";
  toast(`训练已开始${plan}${st.keptHumanGame ? "。你的人机对局已保留，可在「对弈」页继续" : ""}`);
}

// 点「和 AI 下棋」：清空棋盘，在棋盘中央弹出对局设置
function openSetup() {
  if (st.thinking) return;
  closeTrainSetup();
  st.view = "play";
  $("#home").style.display = "none";
  st.mode = "setup"; st.play = null; st.sel = null; st.flip = false;
  st.follow = false; $("#follow").checked = false;
  st.playing = false; syncPlayBtn();
  st.game = null;
  st.positions = [new Array(90).fill(0)]; st.ply = 0;
  drawBoardBase(); drawPosition();
  $("#plyLabel").textContent = "—";
  $("#gameTitle").textContent = "准备和 AI 下棋…";
  $("#moveCard").innerHTML = ""; $("#moveList").innerHTML = "";
  charts.game.data.labels = [];
  charts.game.data.datasets.forEach(d => { d.data = []; });
  charts.game.options.plugins.cursor.ply = 0;
  charts.game.update("none");
  renderPlayers(); renderPlayPanel();
  // 按「游戏设置」里的默认值预选
  document.querySelector(`input[name=side][value="${prefs.side}"]`).checked = true;
  const simsInput = document.querySelector(`input[name=sims][value="${prefs.sims}"]`);
  if (simsInput) simsInput.checked = true;
  $("#playOpp").value = "current";
  $("#playTrain").checked = prefs.train;
  renderOppSelect();
  $("#playResume").style.display = "none";
  api("/api/play").then(ps => { if (ps.active && !ps.finished && st.mode === "setup") $("#playResume").style.display = ""; }).catch(() => {});
  $("#setupOverlay").style.display = "";
  renderPausedBadge();
}

function closeSetup() { $("#setupOverlay").style.display = "none"; renderPausedBadge(); }

const simsValue = () => +document.querySelector('input[name="sims"]:checked').value;

function enterPlay(ps, aiJustMoved = false) {
  closeSetup();
  st.mode = "play";
  st.follow = false; $("#follow").checked = false;
  st.playing = false; syncPlayBtn();
  st.flip = ps.human_side === BLACK;
  drawBoardBase();
  applyPlayState(ps, aiJustMoved);
  renderPausedBadge();
}

function leavePlay() {
  hideVictory();
  if (st.mode === "online" || st.view === "online") stopOnline();
  closeSetup();
  if (st.view === "play") st.view = "train";
  st.mode = "watch"; st.play = null; st.sel = null; st.flip = false;
  st.follow = true; $("#follow").checked = true; st.playing = true; syncPlayBtn();
  drawBoardBase();
  st.game = null;
  if (st.paused) st.playing = false;
  syncPlayBtn();
  renderPlayPanel();
  renderPausedBadge();
  poll();
}

async function playPost(path, body = {}) {
  return api(path, { method: "POST", body: JSON.stringify(body) });
}

// 棋盘下方的对局操作栏：对局中是 悔棋 / 提和 / 认输，结束后显示结果；新对局 / 返回 一直在
function renderPlayBar() {
  const ps = st.play;
  const on = (st.mode === "play" && ps) || st.thinking;
  $("#playBar").style.display = on ? "" : "none";
  $("#infoBar").style.display = on || st.mode === "online" ? "none" : "";
  if (!on) return;
  const busy = st.thinking, finished = ps && ps.finished;
  document.querySelectorAll("#playBar .in-game").forEach(b => { b.style.display = finished ? "none" : ""; });
  $("#btnUndo").disabled = busy || !ps || !ps.game.moves.some(m => m.human);
  $("#btnDraw").disabled = busy || !ps;
  $("#btnResign").disabled = busy || !ps;
  $("#thinkBox").style.display = busy ? "" : "none";
  $("#playBarMsg").style.display = busy ? "none" : "";
  if (busy || !ps) return;
  const opp = `对手：${AI_NAME[-ps.human_side]}（${ps.opponent}，每步推演 ${ps.sims} 轮，${ps.train ? "计入训练" : "不计入训练"}）`;
  $("#playBarMsg").title = opp;
  $("#playBarMsg").innerHTML = finished
    ? `<b>${resultText(ps.winner, ps.reason, false, ps.game)}</b>${ps.winner === ps.human_side ? " 🎉" : ""}`
    : ps.your_turn ? `<b>轮到你走</b>（执${ps.human_side === RED ? "红" : "黑"}）${ps.in_check ? " · <span style='color:#ff8a65'>被将军！</span>" : ""}` : "等待 AI…";
}

function renderPlayPanel() { renderPlayBar(); }

// ---------------------------------------------------------------- AI 思考进度条
let thinkTimer = null;
function setThinkBar(done, total, elapsed) {
  $("#thinkFill").style.width = (total ? Math.min(100, done / total * 100) : 0) + "%";
  $("#thinkText").textContent = `${st.thinkLabel || "AI 思考中…"} ${done}/${total}`;
  const eta = done > 0 && elapsed > 0 ? elapsed / done * (total - done) : null;
  $("#thinkEta").textContent = eta != null ? `约剩 ${eta.toFixed(1)} 秒` : "";
}
function startThinking(total, label = "AI 思考中…") {
  st.thinking = true;
  st.thinkLabel = label;
  setThinkBar(0, total, 0);
  renderPlayBar();
  clearInterval(thinkTimer);
  thinkTimer = setInterval(async () => {
    try {
      const p = await api("/api/play/progress");
      if (p.active && st.thinking) setThinkBar(p.done, p.total, p.elapsed);
    } catch (e) { /* 忽略一次失败的轮询 */ }
  }, 120);
}
function stopThinking() {
  st.thinking = false;
  clearInterval(thinkTimer);
  renderPlayBar();
}

async function sendHumanMove(m) {
  const ps = st.play;
  // 先在本地把这步走出来，再等 AI 回应
  const g = { ...st.game, moves: [...st.game.moves, { m, n: "…", s: ps.human_side, human: true }] };
  st.sel = null;
  startThinking(ps.sims);
  setGame(g, g.moves.length);
  const board = st.positions[st.positions.length - 2];
  playMoveSound({ cap: board[m % 90] !== 0, chk: givesCheck(board, m) }, null);   // 你落子的声音（含将军）
  renderPlayPanel();
  let res;
  try { res = await playPost("/api/play/move", { move: m }); } finally { stopThinking(); }
  applyPlayState(res, !res.error);
  // 你这一步直接绝杀了 AI：补放绝杀音效
  const mv = res.game && res.game.moves;
  if (res.finished && mv && mv.length && mv[mv.length - 1].human && (res.reason === "将死" || res.reason === "困毙")) {
    playMoveSound({ ...mv[mv.length - 1], cap: 0, mate: res.reason }, null);
  }
}

function onBoardClick(e) {
  if ((st.mode !== "play" && st.mode !== "online") || !st.play || st.thinking) return;
  const ps = st.play;
  if (!ps.your_turn || st.ply !== st.game.moves.length) {
    if (ps.your_turn) { setPly(st.game.moves.length); toast("已回到最新局面"); }
    return;
  }
  const svg = $("#board");
  const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
  const p = pt.matrixTransform(svg.getScreenCTM().inverse());
  const c0 = Math.round((p.x - M) / S), r0 = Math.round((p.y - M) / S);
  if (c0 < 0 || c0 > 8 || r0 < 0 || r0 > 9) return;
  const sq = vr(r0) * 9 + vc(c0);          // vr/vc 自身就是逆映射
  const board = st.positions[st.ply];
  if (board[sq] * ps.human_side > 0) { st.sel = st.sel === sq ? null : sq; drawPosition(); return; }
  if (st.sel != null) {
    const m = st.sel * 90 + sq;
    if (ps.legal.includes(m)) { st.mode === "online" ? sendOnlineMove(m) : sendHumanMove(m); return; }
    toast("这一步不合法");
  }
  st.sel = null; drawPosition();
}

let toastTimer;
function toast(text) {
  const t = $("#toast");
  t.textContent = text; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 2200);
}


// ---------------------------------------------------------------- 训练控制
const PARAM_NAMES = { sims: "每步推演轮数", temp_plies: "随机开局步数", c_puct: "探索系数", dir_eps: "探索噪声",
  fast_prob: "快速推演比例", fast_sims: "快速推演轮数",
  lr: "学习率", td_lambda: "回顾 λ", opp_weight: "预测对手权重", replay_ratio: "重放倍数",
  human_repeat: "人机对局份数", freeze_red: "冻结 A（红）学习", freeze_black: "冻结 B（黑）学习" };

function renderParams() {
  const s = st.status;
  if (!s || !s.live_params) { $("#paramForm").innerHTML = '<p class="hint">仅 MCTS 模式支持实时调参。</p>'; return; }
  $("#paramForm").innerHTML = Object.entries(s.live_params).map(([k, p]) => {
    const input = p.type === "bool"
      ? `<label class="switch"><input type="checkbox" data-k="${k}" ${p.value ? "checked" : ""}><span>${p.value ? "已冻结" : "学习中"}</span></label>`
      : `<input type="number" data-k="${k}" value="${p.value}" min="${p.min}" max="${p.max}" step="${p.type === "int" ? 1 : "any"}">`;
    return `<div class="param" title="${p.desc}"><div><b>${PARAM_NAMES[k] || k}</b></div>${input}</div>`;
  }).join("");
  $("#paramForm").querySelectorAll("input").forEach(inp => inp.onchange = async () => {
    const v = inp.type === "checkbox" ? inp.checked : inp.value;
    const res = await playPost("/api/config", { [inp.dataset.k]: v });
    if (res.status) st.status = res.status;
    toast(Object.keys(res.applied || {}).length ? "已生效：" + Object.entries(res.applied).map(([a, b]) => `${PARAM_NAMES[a] || a} = ${b}`).join("，") : "没有变化");
    renderParams(); renderStatus(); renderEvents();
  });
}

function renderEvents() {
  const ev = (st.status && st.status.events) || [];
  const items = ev.map(e => `<div class="ev" title="${e.text}"><span>${new Date(e.time * 1000).toLocaleTimeString()} · 第 ${e.iter} 轮</span>${e.text}</div>`);
  paged("log", $("#eventLog"), $("#logPager"), items, '<p class="hint">还没有人为操作。</p>', renderEvents);
}

async function renderSnapshots() {
  const rows = await api("/api/snapshots");
  st.snapRows = rows;
  drawSnapshots();
}

function drawSnapshots() {
  const rows = st.snapRows || [];
  const items = rows.map(r => `<div class="snap"><span title="${r.name}">${r.name.replace(".pt", "")}</span>
    <span class="hint">${new Date(r.mtime * 1000).toLocaleString()}</span>
    <span><button data-restore="${r.name}" data-sides="red,black">双方回滚</button><button data-restore="${r.name}" data-sides="red">只回滚 A</button><button data-restore="${r.name}" data-sides="black">只回滚 B</button></span></div>`);
  paged("snaps", $("#snapList"), $("#snapPager"), items, '<p class="hint">还没有快照（每 500 轮自动保存一份，也可以手动保存）。</p>', drawSnapshots);
  $("#snapList").querySelectorAll("[data-restore]").forEach(b => b.onclick = async () => {
    const sides = b.dataset.sides.split(",");
    const who = sides.length === 2 ? "A、B 两个棋手" : sides[0] === "red" ? "AI 棋手 A" : "AI 棋手 B";
    if (!confirm(`把${who}的网络回滚到 ${b.dataset.restore}？\n当前网络会被覆盖（建议先“保存当前”）。`)) return;
    const res = await playPost("/api/restore", { name: b.dataset.restore, sides });
    toast(res.ok ? `${who}已回滚` : "回滚失败：" + res.error);
    poll();
  });
}

function syncPlayBtn() { $("#btnPlay").textContent = st.playing ? "⏸" : "▶"; }

function bind() {
  $("#btnRun").onclick = async () => {
    if (st.status && st.status.running) {      // 暂停：一点就生效
      st.status = await api("/api/control", { method: "POST", body: JSON.stringify({ action: "pause" }) });
      renderStatus();
      syncPaused(true);
      toast("训练已暂停，没下完的自我对弈已作废");
      return;
    }
    openTrainSetup();                           // 开始：先切到训练页面、弹出训练设置
  };
  $("#btnHome").onclick = showHome;
  $("#logoHome").onclick = showHome;
  $("#homeTrain").onclick = enterTrainView;
  $("#homePlay").onclick = enterPlayView;
  $("#homeAnalyze").onclick = enterAnalyzeView;
  $("#victory").onclick = hideVictory;   // 「联机对局」按钮在 online.js 里绑定
  $("#btnCancelTrain").onclick = () => { closeTrainSetup(); showHome(); };
  $("#btnConfirmTrain").onclick = confirmTrain;
  for (const id of ["durIters", "durMinutes"]) {   // 点数字框时自动选中对应的那一项
    $("#" + id).addEventListener("focus", () => {
      document.querySelector(`input[name=dur][value=${id === "durIters" ? "iters" : "minutes"}]`).checked = true;
    });
    $("#" + id).addEventListener("input", updateDurHints);
  }

  $("#btnPlay").onclick = () => {
    st.playing = !st.playing;
    if (st.playing && st.game && st.ply >= st.game.moves.length) setPly(0);
    syncPlayBtn();
  };
  document.querySelectorAll("[data-nav]").forEach(b => b.onclick = () => {
    st.playing = false; syncPlayBtn();
    const n = st.game ? st.game.moves.length : 0;
    setPly({ first: 0, prev: st.ply - 1, next: st.ply + 1, last: n }[b.dataset.nav]);
  });
  $("#speed").onchange = e => setPref("speed", +e.target.value);
  $("#follow").onchange = e => st.follow = e.target.checked;
  $("#arrows").onchange = e => setPref("arrows", e.target.checked);
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "games") { renderOpening(); renderGameList(); }
    if (b.dataset.tab === "analysis") renderMoveList();
    if (b.dataset.tab === "curves") renderCurves();
    if (b.dataset.tab === "control") { renderParams(); renderEvents(); renderSnapshots(); refreshElo(); }
    if (b.dataset.tab === "curves") refreshElo();
  });
  $("#board").addEventListener("click", onBoardClick);
  $("#moveList").onclick = e => {
    const c = e.target.closest(".mv[data-ply]");
    if (!c) return;
    st.playing = false; syncPlayBtn(); setPly(+c.dataset.ply);
  };
  document.querySelectorAll(".subtabs button").forEach(b => b.onclick = () => {
    document.querySelectorAll(".subtabs button").forEach(x => x.classList.toggle("active", x === b));
    document.querySelectorAll("#tab-control .sub").forEach(x => x.classList.toggle("active", x.id === "sub-" + b.dataset.sub));
    if (b.dataset.sub === "elo") refreshElo();
    if (b.dataset.sub === "snaps") renderSnapshots();
    if (b.dataset.sub === "log") renderEvents();
  });
  let resizeT;
  window.addEventListener("resize", () => {   // 窗口大小变了，重新计算每页放几行
    clearTimeout(resizeT);
    resizeT = setTimeout(() => { renderMoveList(); renderGameList(); renderEloPanel(); renderEvents(); drawSnapshots(); }, 150);
  });
  $("#btnNewGame").onclick = async () => {
    const side = +document.querySelector('input[name="side"]:checked').value;
    const sims = simsValue();
    $("#btnNewGame").disabled = true;
    // 关掉弹层、摆好棋子（执黑时棋盘翻转），切到「对弈」页看 AI 思考
    closeSetup();
    st.flip = side === BLACK;
    drawBoardBase();
    st.positions = [parseFen(INIT_FEN)]; st.ply = 0; drawPosition();
    document.querySelector('.tabs button[data-tab="analysis"]').click();   // 看 AI 每步的思考
    if (side === BLACK) startThinking(sims);   // 你执黑：AI 先走
    let ps;
    try {
      ps = await playPost("/api/play/new", { side, sims, train: $("#playTrain").checked, snapshot: $("#playOpp").value });
    } finally { stopThinking(); $("#btnNewGame").disabled = false; }
    if (ps.error) { toast(ps.error); openSetup(); return; }
    enterPlay(ps, side === BLACK);   // 你执黑时 AI 先走了一步
  };
  $("#btnCancelSetup").onclick = showHome;
  document.querySelectorAll(".open-setup").forEach(b => b.onclick = openSetup);
  $("#playResume").onclick = async () => enterPlay(await api("/api/play"));
  $("#btnUndo").onclick = async () => applyPlayState(await playPost("/api/play/undo"));
  $("#btnResign").onclick = async () => {
    if (!confirm("确定认输？这盘棋会记为你输。")) return;
    applyPlayState(await playPost("/api/play/resign"));
  };
  $("#btnDraw").onclick = async () => {
    const opp = AI_NAME[-st.play.human_side];
    startThinking(Math.max(st.play.sims, 32), `${opp} 正在考虑是否同意和棋…`);
    let res;
    try { res = await playPost("/api/play/draw"); } finally { stopThinking(); }
    applyPlayState(res);
    if (res.draw) {
      const v = (res.draw.ai_value >= 0 ? "+" : "") + res.draw.ai_value.toFixed(2);
      toast(res.draw.accepted ? `🤝 ${opp} 同意和棋（它对局面的评估 ${v}，不认为自己占优）`
        : `✋ ${opp} 拒绝和棋：它认为自己占优（评估 ${v}），继续下吧`);
    }
  };
  $("#btnLeave").onclick = leavePlay;
  $("#playOpp").onchange = syncTrainBox;
  $("#soundOn").checked = sound.on;
  $("#soundOn").onchange = e => {
    if (e.target.checked) audioCtx();
    setPref("sound", e.target.checked);
  };
  // 游戏设置面板
  $("#homeSettings").onclick = openSettings;
  $("#settingsBack").onclick = closeSettings;
  $("#setVolume").oninput = e => setPref("volume", +e.target.value);
  renderSfxList();
  $("#setArrows").onchange = e => setPref("arrows", e.target.checked);
  $("#setPieceStyle").onchange = e => setPref("pieceStyle", e.target.value);
  $("#setSpeed").onchange = e => setPref("speed", +e.target.value);
  $("#setReset").onclick = () => {
    if (!confirm("恢复所有游戏设置为默认值？")) return;
    Object.assign(prefs, DEFAULT_PREFS);
    savePrefs(); applyPrefs(); renderSettings(); loadVoiceClips();
    toast("已恢复默认设置");
  };
  // 解锁浏览器音频：页面上任何一次点击或按键都会尝试；解锁成功前一直尝试
  for (const ev of ["pointerdown", "keydown", "touchstart"]) {
    document.addEventListener(ev, () => {
      // 记下“按下的那一刻是否还没解锁”：解锁在按下时就完成了，等 click 到来时状态已经变了
      sound.wasLocked = $("#soundLabel").classList.contains("locked");
      if (sound.on && (!sound.ctx || sound.ctx.state !== "running")) audioCtx();
    }, true);
  }
  $("#soundLabel").addEventListener("click", e => {
    if (sound.wasLocked) {   // 锁定状态下点它 = 开启声音，而不是关掉开关
      e.preventDefault();
      sound.wasLocked = false;
      sound.on = true; $("#soundOn").checked = true;
      audioCtx();
      syncSoundLabel();
    }
  });
  if (sound.on) audioCtx();   // 最近用过这个页面的话，浏览器可能直接允许出声
  syncSoundLabel();
  $("#btnElo").onclick = async () => {
    const r = await playPost("/api/elo/run");
    toast(r.jobs ? `已派发 ${r.jobs} 组对战，几分钟后出结果` : "这一轮已经测过了，等下一轮再试");
    refreshElo();
  };
  $("#btnSnapshot").onclick = async () => { const r = await playPost("/api/snapshot"); toast("已保存 " + r.name); renderSnapshots(); };
  $("#gameList").onclick = e => {
    const row = e.target.closest(".g");
    if (!row) return;
    if (st.mode !== "watch") leavePlay();
    $("#follow").checked = st.follow = false;
    st.playing = st.view !== "analyze"; syncPlayBtn();   // 分析模式下选中后停在开局，自己逐步看
    loadGame(+row.dataset.id);
  };
  document.addEventListener("keydown", e => {
    if (["SELECT", "INPUT"].includes(e.target.tagName)) return;
    if (e.key === "ArrowLeft") { st.playing = false; syncPlayBtn(); setPly(st.ply - 1); }
    if (e.key === "ArrowRight") { st.playing = false; syncPlayBtn(); setPly(st.ply + 1); }
    if (e.key === " ") { e.preventDefault(); $("#btnPlay").click(); }
  });
}

drawBoardBase();
initCharts();
bind();
applyPrefs();
loadCustomSfx();
loadWood();
loadVoiceClips();
drawPosition();
renderPlayers();
requestAnimationFrame(tick);

// 训练观战相关的轮询：只在主机上启动（访客只能联机对局，这些接口对访客是拒绝的）
function startHostPolling() {
  loadSamples();
  poll();
  setInterval(poll, 2000);
  // 训练观战跟随实时对局时，0.4 秒取一次新着法
  setInterval(() => { if (st.mode === "watch" && st.follow && st.playing && st.status && st.status.running) followLive(); }, 400);
  refreshElo();
  setInterval(refreshElo, 15000);
  setInterval(() => { if ($("#tab-games").classList.contains("active")) renderOpening(); }, 15000);
}

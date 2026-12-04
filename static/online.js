"use strict";
// ---------------------------------------------------------------- 联机对局（人对人）
// 房主：主界面「联机对局」→ 选执子 → 创建房间 → 把邀请链接发给朋友。
// 朋友：打开链接（…/?room=房间号）→ 填名字 → 加入。朋友那边是“访客”，只能看到这盘棋。
// 双方用长轮询等对方的动作；令牌存在各自浏览器的 localStorage，刷新页面会自动回到原来的座位。
const net = { local: true, lan: [], room: null, token: null, host: false, v: -1, gen: 0, ctrl: null, noticeV: 0 };
const OFFER_NAME = { undo: "悔棋", draw: "和棋", rematch: "再来一局" };
const sleep = ms => new Promise(r => setTimeout(r, ms));

function store(key, value) { try { value == null ? localStorage.removeItem(key) : localStorage.setItem(key, value); } catch (e) { /* 无痕模式 */ } }
function load(key) { try { return localStorage.getItem(key); } catch (e) { return null; } }
function savedSeat(rid) { try { return JSON.parse(load("xq-room-" + rid) || "null"); } catch (e) { return null; } }

const roomApi = (path, body, signal) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
const act = async (action, extra = {}) => applyRoom(await roomApi("/api/room/act", { room: net.room, token: net.token, action, ...extra }));
const oppName = () => (st.play && st.play.names[-st.play.side]) || "对方";

// ---------------------------------------------------------------- 启动：判断是主机还是访客
async function bootOnline() {
  let who = { local: true, lan: [] };
  try { who = await api("/api/whoami"); } catch (e) { /* 旧服务器：当作本机 */ }
  net.local = who.local !== false;
  net.lan = who.lan || [];
  if (net.local) startHostPolling();
  else {
    document.body.classList.add("guest");
    $("#home").style.display = "none";
    $("#statBlock").innerHTML = "";
  }
  const rid = (new URLSearchParams(location.search).get("room") || "").toUpperCase();
  if (rid) return openRoomLink(rid);
  if (!net.local) {      // 访客没带房间号：只提示用邀请链接
    prepareOnlineBoard("联机对局");
    showPanel("onJoin");
    $("#onFrom").textContent = "请用朋友发来的邀请链接打开这个页面。";
    $("#onJoinName").style.display = "none";
    $("#onJoinBtn").style.display = "none";
    document.querySelector("#onJoin .setup-sub").style.display = "none";
  }
}

// ---------------------------------------------------------------- 进入 / 离开
function prepareOnlineBoard(title) {
  closeTrainSetup();
  closeSetup();
  if (st.mode === "play" || st.mode === "online") leavePlay();
  st.view = "online";
  $("#home").style.display = "none";
  st.mode = "setup"; st.play = null; st.sel = null; st.flip = false;
  st.follow = false; $("#follow").checked = false;
  st.playing = false; syncPlayBtn();
  st.game = null;
  st.positions = [parseFen(INIT_FEN)]; st.ply = 0;
  drawBoardBase(); drawPosition();
  $("#plyLabel").textContent = "—";
  $("#gameTitle").textContent = title;
  $("#moveCard").innerHTML = ""; $("#moveList").innerHTML = "";
  if (charts.game) {
    charts.game.data.labels = [];
    charts.game.data.datasets.forEach(d => { d.data = []; });
    charts.game.update("none");
  }
  renderOnlinePlayers(); renderPlayBar(); renderPausedBadge();
  $("#infoBar").style.display = "none";
}

// 主界面「联机对局」：有没下完的房间就回去，否则创建新房间
async function enterOnlineView() {
  prepareOnlineBoard("联机对局");
  const last = load("xq-last-room");
  const seat = last && savedSeat(last);
  if (seat) {
    try {
      const r = await roomApi("/api/room/join", { room: last, token: seat.token });
      if (r.token && !r.finished) return enterOnline(r, seat.host);
    } catch (e) { /* 房间没了 */ }
  }
  showCreate();
}

// 通过邀请链接打开：已经坐过这个房间就直接回座位，否则填名字加入
async function openRoomLink(rid) {
  prepareOnlineBoard("加入联机对局");
  const seat = savedSeat(rid);
  if (seat) {
    try {
      const r = await roomApi("/api/room/join", { room: rid, token: seat.token });
      if (r.token) return enterOnline(r, seat.host);
    } catch (e) { /* 走下面的加入流程 */ }
  }
  showPanel("onJoin");
  $("#onFrom").innerHTML = `朋友邀请你下一盘象棋<br><small class="hint">房间号 ${rid}</small>`;
  $("#onJoinName").value = load("xq-name") || "";
  $("#onJoinErr").textContent = "";
  $("#onJoinBtn").onclick = async () => {
    const name = $("#onJoinName").value.trim();
    if (!name) { $("#onJoinErr").textContent = "填个名字吧，对方会看到"; return; }
    store("xq-name", name);
    $("#onJoinBtn").disabled = true;
    try {
      const r = await roomApi("/api/room/join", { room: rid, name });
      if (r.error) { $("#onJoinErr").textContent = r.error; return; }
      enterOnline(r, false);
    } catch (e) { $("#onJoinErr").textContent = "连不上主机，请确认链接和网络"; }
    finally { $("#onJoinBtn").disabled = false; }
  };
  setTimeout(() => $("#onJoinName").focus(), 50);
}

function enterOnline(r, host) {
  net.room = r.room; net.token = r.token; net.host = !!host; net.v = -1;
  net.noticeV = r.notice ? r.notice.v : 0;
  store("xq-room-" + r.room, JSON.stringify({ token: r.token, host: net.host }));
  if (net.host) store("xq-last-room", r.room);
  history.replaceState(null, "", "?room=" + r.room);
  $("#onlineOverlay").style.display = "none";
  st.mode = "online"; st.view = "online"; st.play = null; st.game = null;
  applyRoom(r, true);
  if (net.host && !r.joined) showInvite();
  onlineLoop(++net.gen);
}

// 离开联机（leavePlay 会调用）：停掉长轮询；房间留在服务器上，朋友那边不受影响
function stopOnline() {
  net.gen++;
  if (net.ctrl) net.ctrl.abort();
  net.room = null; net.token = null;
  st.play = null;
  $("#onlineBar").style.display = "none";
  $("#onlineOverlay").style.display = "none";
  history.replaceState(null, "", location.pathname);
}

async function onlineLoop(gen) {
  let fails = 0;
  while (gen === net.gen && st.mode === "online" && net.room) {
    const ctrl = new AbortController();
    net.ctrl = ctrl;
    try {
      const r = await roomApi("/api/room/wait", { room: net.room, token: net.token, since: net.v }, ctrl.signal);
      if (gen !== net.gen) return;
      fails = 0;
      applyRoom(r);
      if (r.gone) return;
    } catch (e) {
      if (ctrl.signal.aborted || gen !== net.gen) return;
      fails++;
      $("#onMsg").textContent = "连接中断，正在重连…";
      await sleep(Math.min(5000, 600 * fails));
    }
  }
}

// ---------------------------------------------------------------- 收到房间状态
function applyRoom(r, initial = false) {
  if (!r) return;
  if (r.gone) {
    toast(r.error || "房间已经不存在了");
    store("xq-room-" + net.room, null);
    if (net.local) showHome(); else { stopOnline(); prepareOnlineBoard("联机对局"); showPanel("onJoin"); $("#onFrom").textContent = r.error || "房间已经不存在了"; }
    return;
  }
  if (r.error && !initial) toast(r.error);
  if (!r.room) return;
  if (r.version < net.v) return;          // 比手上的状态还旧（并发请求晚到）：丢掉
  const prev = st.play;
  const mv = r.game.moves, g = st.game;
  const sameGame = g && g.gid === r.game.gid;
  const changed = !sameGame || g.moves.length !== mv.length || g.winner !== r.winner || g.reason !== r.reason
    || (mv.length && g.moves[mv.length - 1] && g.moves[mv.length - 1].n !== mv[mv.length - 1].n);
  const oppMoved = !initial && sameGame && mv.length === g.moves.length + 1 && mv[mv.length - 1].s !== r.side;
  // 刚刚分出胜负、而且是你赢：草书“胜”盖住棋盘
  if (!initial && prev && prev.round === r.round && !prev.finished && r.finished && r.winner === r.side) {
    const by = r.reason === "认输" ? `${oppName()} 认输了` : `你执${r.side === RED ? "红" : "黑"}战胜了 ${oppName()}`;
    showVictory(r.reason, by);
  }
  if (!r.finished) hideVictory();
  st.play = { ...r, human_side: r.side };
  net.v = Math.max(net.v, r.version);
  if (!prev || prev.side !== r.side) { st.flip = r.side === BLACK; drawBoardBase(); }
  if (changed) {
    st.sel = null;
    setGame(r.game, mv.length);
    if (oppMoved) playMoveSound(mv[mv.length - 1]);
  } else drawPosition();
  // 一次性提示：对方加入、拒绝了悔棋、同意和棋、新的一盘……
  if (r.notice && r.notice.v > net.noticeV) {
    net.noticeV = r.notice.v;
    if (!initial) toast(r.notice.text);
  }
  if (prev && !prev.joined && r.joined && $("#onlineOverlay").style.display !== "none") {
    $("#onlineOverlay").style.display = "none";
  }
  renderOnlinePlayers();
  renderOnlineBar();
}

// ---------------------------------------------------------------- 走棋
async function sendOnlineMove(m) {
  const r = st.play;
  st.sel = null;
  const board = st.positions[st.positions.length - 1];
  playMoveSound({ cap: board[m % 90] !== 0, chk: givesCheck(board, m) }, null);
  // 先在本地走出来，服务器确认后再以服务器为准
  const g = { ...st.game, moves: [...st.game.moves, { m, n: "…", s: r.side, human: true }] };
  st.play = { ...r, your_turn: false, legal: [] };
  setGame(g, g.moves.length);
  renderOnlineBar();
  let res;
  try { res = await roomApi("/api/room/act", { room: net.room, token: net.token, action: "move", move: m }); }
  catch (e) { toast("网络出错，这步没走成"); st.play = r; setGame(r.game, r.game.moves.length); renderOnlineBar(); return; }
  if (res.error) { st.game = null; }      // 被拒绝：强制按服务器状态重画
  applyRoom(res);
  const mv = res.game && res.game.moves;
  const last = mv && mv[mv.length - 1];
  if (res.finished && last && last.s === res.side && (res.reason === "将死" || res.reason === "困毙")) {
    playMoveSound({ ...last, cap: 0, mate: res.reason }, null);
  }
}

// ---------------------------------------------------------------- 界面
function showPanel(id) {
  for (const p of ["onCreate", "onInvite", "onJoin"]) $("#" + p).style.display = p === id ? "" : "none";
  $("#onlineOverlay").style.display = "";
}

function showCreate() {
  showPanel("onCreate");
  $("#onName").value = load("xq-name") || "";
  setTimeout(() => $("#onName").focus(), 50);
}

function inviteLinks() {
  const hosts = net.lan.length ? net.lan : [{ url: `http://你的局域网IP:${location.port || 80}`, label: "没检测到局域网地址：把这里换成你电脑的 IP" }];
  return hosts.map(h => ({ url: `${h.url}/?room=${net.room}`, label: h.label }));
}

async function showInvite() {
  try { const who = await api("/api/whoami"); if (who.lan) net.lan = who.lan; } catch (e) { /* 用旧的地址列表 */ }   // 隧道可能是后来才开的
  showPanel("onInvite");
  $("#onCode").textContent = net.room;
  $("#onLinks").innerHTML = inviteLinks().map((x, i) =>
    `<small class="hint">${x.label}</small><div class="on-link"><input readonly value="${x.url}" id="onLink${i}"><button class="btn" data-i="${i}">复制</button></div>`).join("");
  $("#onLinks").querySelectorAll("button").forEach(b => b.onclick = () => copyText($("#onLink" + b.dataset.i)));
  renderInviteWait();
}

function renderInviteWait() {
  const r = st.play;
  const joined = r && r.joined;
  $("#onWait").className = "on-wait" + (joined ? " joined" : "");
  $("#onWait").innerHTML = joined ? `✔ ${oppName()} 已加入` : '<span class="dot-pulse"></span>等待朋友加入…';
  $("#onInviteClose").style.display = joined ? "" : "none";
}

async function copyText(input) {
  try { await navigator.clipboard.writeText(input.value); }
  catch (e) { input.select(); document.execCommand("copy"); }
  toast("邀请链接已复制，发给朋友吧");
}

function renderOnlinePlayers() {
  const r = st.play;
  for (const [id, sd, ch, cls, sideTxt] of [["#cardRed", RED, "帥", "red", "执红"], ["#cardBlack", BLACK, "將", "black", "执黑"]]) {
    const name = r ? r.names[sd] : null;
    const you = r && r.side === sd;
    const on = r && r.online[sd];
    const status = !r ? "" : you ? "你" : !name ? "未加入" : on ? "在线" : "已离开";
    $(id).className = "player" + (r && !r.finished && r.joined && r.to_move === sd ? " to-move" : "");
    $(id).innerHTML = `<div class="avatar ${cls}">${ch}</div>
      <div><div class="name">${name ? name + (you ? "（你）" : "") : r ? "等待加入…" : sideTxt}</div>
      <div class="meta">${r ? `<span class="on-dot${you || on ? " on" : ""}"></span>${status} · ${sideTxt}` : "联机对局"}</div></div>`;
  }
}

function renderOnlineBar() {
  const r = st.play;
  const on = st.mode === "online" && r;
  $("#onlineBar").style.display = on ? "" : "none";
  if (!on) return;
  $("#infoBar").style.display = "none";
  $("#playBar").style.display = "none";
  const fin = r.finished, mine = r.offer && r.offer.by === r.side, theirs = r.offer && r.offer.by !== r.side;
  // 有请求要回应时，这一行只放请求和“同意 / 拒绝”，其它按钮先收起来
  document.querySelectorAll("#onlineBar .on-game").forEach(b => { b.style.display = fin || !r.joined || theirs ? "none" : ""; });
  document.querySelectorAll("#onlineBar .on-end").forEach(b => { b.style.display = fin && !theirs ? "" : "none"; });
  document.querySelectorAll("#onlineBar .host-only").forEach(b => { b.style.display = net.host && !theirs ? "" : "none"; });
  $("#onMsg").style.display = theirs ? "none" : "";
  $("#onUndo").disabled = !!mine || !r.game.moves.some(m => m.s === r.side);
  $("#onDraw").disabled = !!mine;
  $("#onRematch").disabled = !!mine;
  $("#onAsk").style.display = theirs ? "" : "none";
  if (theirs) $("#onAskText").textContent = `${oppName()} ${r.offer.type === "rematch" ? "想再来一局（交换红黑）" : "请求" + OFFER_NAME[r.offer.type]}`;
  const away = r.joined && !r.online[-r.side] ? `<small class="hint">（${oppName()} 暂时离开了）</small>` : "";
  let msg;
  if (!r.joined) msg = `等待朋友加入… <small class="hint">房间号 ${r.room}</small>`;
  else if (mine) msg = `已${r.offer.type === "draw" ? "提议和棋" : r.offer.type === "undo" ? "请求悔棋" : "邀请再来一局"}，等对方回应… <a href="#" id="onCancelOffer">撤回</a>`;
  else if (fin) msg = `<b>${resultText(r.winner, r.reason, false, r.game)}</b>${r.winner === r.side ? " 🎉" : ""}`;
  else if (r.your_turn) msg = `<b>轮到你走</b>（执${r.side === RED ? "红" : "黑"}）${r.in_check ? " · <span style='color:#ff8a65'>被将军！</span>" : ""}`;
  else msg = `等 ${oppName()} 走棋…`;
  $("#onMsg").innerHTML = msg + (theirs ? "" : away);
  const c = $("#onCancelOffer");
  if (c) c.onclick = e => { e.preventDefault(); act("cancel"); };
  if ($("#onInvite").style.display !== "none") renderInviteWait();
}

// ---------------------------------------------------------------- 按钮
function bindOnline() {
  $("#homeOnline").onclick = enterOnlineView;
  $("#onCancel").onclick = showHome;
  $("#onCreateBtn").onclick = async () => {
    const name = $("#onName").value.trim() || "房主";
    store("xq-name", name);
    const side = +document.querySelector('input[name="onSide"]:checked').value;
    $("#onCreateBtn").disabled = true;
    try {
      const r = await roomApi("/api/room/create", { side, name });
      if (r.error) { toast(r.error); return; }
      enterOnline(r, true);
    } finally { $("#onCreateBtn").disabled = false; }
  };
  $("#onInviteBack").onclick = showHome;
  $("#onInviteClose").onclick = () => { $("#onlineOverlay").style.display = "none"; };
  $("#onShowInvite").onclick = showInvite;
  $("#onLeave").onclick = showHome;
  $("#onUndo").onclick = () => act("offer", { type: "undo" });
  $("#onDraw").onclick = () => { if (confirm(`向 ${oppName()} 提议和棋？`)) act("offer", { type: "draw" }); };
  $("#onResign").onclick = () => { if (confirm("确定认输吗？")) act("resign"); };
  $("#onRematch").onclick = () => act("offer", { type: "rematch" });
  $("#onAccept").onclick = () => act("respond", { accept: true });
  $("#onReject").onclick = () => act("respond", { accept: false });
  for (const [input, btn] of [["#onName", "#onCreateBtn"], ["#onJoinName", "#onJoinBtn"]]) {
    $(input).addEventListener("keydown", e => { if (e.key === "Enter") $(btn).click(); });
  }
}

bindOnline();
bootOnline();

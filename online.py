"""联机对局：邀请朋友通过浏览器和你下棋（人对人）。

- 房主创建房间，选执红 / 执黑 / 随机，得到一个邀请链接；朋友打开链接、填名字就加入另一方。
- 每个座位有一个随机令牌（只存在各自浏览器里），走子、悔棋、提和、认输都要带令牌，别人冒充不了。
- 双方用“长轮询”等对方的动作：请求挂在服务器上，对方一走棋就立刻返回，最长 25 秒。
- 着法合法性、将死 / 困毙 / 超步数等判定全部由服务器上的 xiangqi.Game 负责，和训练用的是同一套规则。
- 悔棋、提和、再来一局都要对方同意；对局结束后存档到 archive/online_*.jsonl.gz。
"""
import secrets
import threading
import time

from xiangqi import BLACK, RED, Game, notation

ROOM_TTL = 6 * 3600          # 6 小时没有任何动静的房间自动清掉
WAIT_MAX = 25                # 长轮询最长等待秒数
SIDE_NAME = {RED: "红", BLACK: "黑"}
OFFER_NAME = {"undo": "悔棋", "draw": "和棋", "rematch": "再来一局"}


def _code():
    # 6 位房间号：去掉容易看混的 0/O、1/I/L
    return "".join(secrets.choice("23456789ABCDEFGHJKMNPQRSTUVWXYZ") for _ in range(6))


class Room:
    def __init__(self, rid, max_plies, no_capture):
        self.id = rid
        self.max_plies, self.no_capture = max_plies, no_capture
        self.cond = threading.Condition()
        self.version = 0
        self.tokens = {}         # side -> token
        self.names = {}          # side -> 名字
        self.seen = {}           # side -> 最近一次请求的时间（判断对方是否在线）
        self.round = 0           # 第几盘（再来一局会 +1，并交换红黑）
        self.touched = time.time()
        self.archive_cb = None
        self._new_game()

    def _new_game(self):
        self.game = Game(self.max_plies, self.no_capture)
        self.record = []
        self.finished, self.winner, self.reason = False, None, None
        self.offer = None        # {"type": undo/draw/rematch, "by": side}
        self.notice = None       # 最近一条提示（对方拒绝了悔棋……），带版本号，前端只弹一次
        self.round += 1
        self.started = time.time()

    # ------------------------------------------------------------ 内部
    def _bump(self, notice=None):
        self.version += 1
        self.touched = time.time()
        if notice:
            self.notice = {"v": self.version, **notice}
        self.cond.notify_all()

    def side_of(self, token):
        for s, t in self.tokens.items():
            if token and secrets.compare_digest(t.encode(), str(token).encode()):
                return s
        return None

    def _push(self, m, side):
        g = self.game
        rec = {"m": m, "n": notation(g.board, m), "s": side, "human": True, "nl": len(g.legal_moves())}
        cap = g.push(m)
        rec["cap"], rec["mat"], rec["chk"] = cap, g.material(), g.in_check()
        self.record.append(rec)
        done, winner, reason = g.status()
        if done:
            self._finish(winner, reason)

    def _finish(self, winner, reason):
        self.finished, self.winner, self.reason = True, winner, reason
        self.offer = None
        if self.archive_cb:
            try:
                self.archive_cb(self)
            except Exception as e:   # 存档失败不影响对局
                print("联机对局存档失败：", e)

    def _replay(self, n):
        g = Game(self.max_plies, self.no_capture)
        for r in self.record[:n]:
            g.push(r["m"])
        self.game = g
        self.record = self.record[:n]

    # ------------------------------------------------------------ 动作（调用方持有 cond）
    def move(self, side, m):
        g = self.game
        if self.finished:
            return "对局已经结束"
        if len(self.tokens) < 2:
            return "朋友还没加入"
        if g.side != side:
            return "还没轮到你"
        if m not in g.legal_moves():
            return "这一步不合法"
        if self.offer and self.offer["type"] in ("undo", "draw"):
            self.offer = None    # 走棋就当作放弃 / 拒绝当前的请求
        self._push(m, side)
        self._bump()
        return None

    def resign(self, side):
        if self.finished:
            return "对局已经结束"
        self._finish(-side, "认输")
        self._bump({"text": f"{self.names.get(side, SIDE_NAME[side] + '方')}认输了"})
        return None

    def propose(self, side, kind):
        if kind not in OFFER_NAME:
            return "未知请求"
        if kind == "rematch":
            if not self.finished:
                return "对局还没结束"
        else:
            if self.finished:
                return "对局已经结束"
            if len(self.tokens) < 2:
                return "朋友还没加入"
        if kind == "undo" and not any(r["s"] == side for r in self.record):
            return "你还没走过棋，没有可以悔的"
        if self.offer and self.offer["by"] == -side and self.offer["type"] == kind:
            return self.respond(side, True)          # 双方同时提出同一件事：直接成立
        self.offer = {"type": kind, "by": side}
        self._bump()
        return None

    def respond(self, side, accept):
        o = self.offer
        if not o or o["by"] == side:
            return "没有需要你回应的请求"
        self.offer = None
        who = self.names.get(side, SIDE_NAME[side] + "方")
        if not accept:
            self._bump({"text": f"{who}拒绝了{OFFER_NAME[o['type']]}", "to": o["by"]})
            return None
        if o["type"] == "undo":
            # 退回到提出方上一步之前（如果对方已经回了一步，一起退掉）
            idx = max(i for i, r in enumerate(self.record) if r["s"] == o["by"])
            self._replay(idx)
            self._bump({"text": f"{who}同意了悔棋"})
        elif o["type"] == "draw":
            self._finish(0, "议和")
            self._bump({"text": "双方同意和棋"})
        else:   # 再来一局：交换红黑
            self.tokens = {-s: t for s, t in self.tokens.items()}
            self.names = {-s: n for s, n in self.names.items()}
            self.seen = {-s: v for s, v in self.seen.items()}
            self._new_game()
            self._bump({"text": f"第 {self.round} 盘开始，双方交换红黑"})
        return None

    # ------------------------------------------------------------ 状态
    def state(self, side, error=None):
        g = self.game
        now = time.time()
        your_turn = side is not None and not self.finished and len(self.tokens) == 2 and g.side == side
        game = {"id": "online", "gid": f"online-{self.id}-{self.round}", "label": "联机对局", "online": True,
                "iter": self.round, "winner": self.winner, "reason": self.reason, "plies": g.ply, "moves": self.record,
                "red": self.names.get(RED, "等待加入…"), "black": self.names.get(BLACK, "等待加入…")}
        return {"active": True, "room": self.id, "version": self.version, "round": self.round,
                "side": side, "names": {str(s): n for s, n in self.names.items()},
                "joined": len(self.tokens) == 2,
                "online": {str(s): now - t < WAIT_MAX + 10 for s, t in self.seen.items()},
                "finished": self.finished, "winner": self.winner, "reason": self.reason,
                "your_turn": your_turn, "to_move": g.side,
                "in_check": g.in_check() if not self.finished else False,
                "legal": g.legal_moves() if your_turn else [],
                "offer": self.offer, "notice": self.notice, "game": game, "error": error}


class Lobby:
    def __init__(self, cfg, archive=None):
        self.cfg = cfg
        self.archive = archive
        self.rooms = {}
        self.lock = threading.Lock()

    def _gc(self):
        now = time.time()
        for rid in [r for r, room in self.rooms.items() if now - room.touched > ROOM_TTL]:
            del self.rooms[rid]

    def _archive(self, room):
        if not self.archive:
            return
        st = room.state(None)["game"]
        self.archive.write("online", dict(st, time=time.time(), room=room.id, round=room.round,
                                          started=room.started))

    def get(self, rid):
        with self.lock:
            return self.rooms.get((rid or "").upper())

    def create(self, side, name):
        if side not in (RED, BLACK):
            side = secrets.choice((RED, BLACK))
        with self.lock:
            self._gc()
            rid = _code()
            while rid in self.rooms:
                rid = _code()
            room = Room(rid, self.cfg.get("max_plies", 300), self.cfg.get("no_capture", 120))
            room.archive_cb = self._archive
            self.rooms[rid] = room
        token = secrets.token_urlsafe(18)
        with room.cond:
            room.tokens[side] = token
            room.names[side] = name
            room.seen[side] = time.time()
            room._bump()
            return token, room.state(side)

    def join(self, rid, name, token=None):
        room = self.get(rid)
        if room is None:
            return None, {"error": "房间不存在或已过期，请让朋友重新发邀请"}
        with room.cond:
            side = room.side_of(token)
            if side is not None:        # 刷新页面 / 断线重连：凭令牌回到原来的座位
                room.seen[side] = time.time()
                return token, room.state(side)
            free = [s for s in (RED, BLACK) if s not in room.tokens]
            if not free:
                return None, {"error": "这个房间已经满了"}
            side = free[0]
            token = secrets.token_urlsafe(18)
            room.tokens[side] = token
            room.names[side] = name if name and name != room.names.get(-side) else f"{name or '朋友'}（{SIDE_NAME[side]}）"
            room.seen[side] = time.time()
            room._bump({"text": f"{room.names[side]} 加入了房间"})
            return token, room.state(side)

    def wait(self, rid, token, since):
        """长轮询：版本号比 since 新就立刻返回，否则最多等 WAIT_MAX 秒。"""
        room = self.get(rid)
        if room is None:
            return {"error": "房间不存在或已过期", "gone": True}
        with room.cond:
            side = room.side_of(token)
            if side is None:
                return {"error": "你不在这个房间里", "gone": True}
            was_online = room.seen.get(side, 0) > time.time() - WAIT_MAX - 10
            room.seen[side] = time.time()
            if not was_online:
                room._bump()    # 对方能看到你重新上线
            deadline = time.time() + WAIT_MAX
            while room.version <= since:
                left = deadline - time.time()
                if left <= 0:
                    break
                room.cond.wait(left)
            side = room.side_of(token)     # 等待期间可能“再来一局”交换了红黑：按令牌重新取座位
            room.seen[side] = time.time()
            return room.state(side)

    def act(self, rid, token, action, body):
        room = self.get(rid)
        if room is None:
            return {"error": "房间不存在或已过期", "gone": True}
        with room.cond:
            side = room.side_of(token)
            if side is None:
                return {"error": "你不在这个房间里", "gone": True}
            room.seen[side] = time.time()
            if action == "move":
                err = room.move(side, int(body.get("move", -1)))
            elif action == "resign":
                err = room.resign(side)
            elif action == "offer":
                err = room.propose(side, body.get("type"))
            elif action == "respond":
                err = room.respond(side, bool(body.get("accept")))
            elif action == "cancel":
                err = None
                if room.offer and room.offer["by"] == side:
                    room.offer = None
                    room._bump()
            else:
                err = "未知操作"
            return room.state(room.side_of(token), err)   # 再来一局会交换红黑：按令牌重新取座位

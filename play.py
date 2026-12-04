"""人机对弈会话：人和正在训练的红方/黑方 AI 下棋，对局可以计入训练。

计入训练时：
- 人走的局面：策略目标 = 人的着法（与人同色的 AI 把它当作“示范”来学；对手 AI 把它当作“对手会怎么走”来学）
- AI 走的局面：策略目标 = AI 自己的搜索访问分布
- 价值目标：最终胜负
"""
import threading
import time

import numpy as np
import torch

from elo import load_pair
from mcts import describe_root, search
from model import Net
from xiangqi import BLACK, RED, Game, notation


# 提和时 AI 的判断标准：它评估自己的局面分（−1 必败 … +1 必胜）不高于这个值就同意和棋，
# 也就是说只要它不认为自己明显占优，就接受。
DRAW_ACCEPT = 0.1


class PlaySession:
    def __init__(self, trainer):
        self.t = trainer
        self.lock = threading.Lock()
        self.game = None
        self.seq = 0
        # AI 思考进度：由搜索线程写，进度接口直接读（不加锁，读到稍旧的值也无妨）
        self.progress = {"active": False, "done": 0, "total": 0, "t0": 0.0}
        self.reset_state()

    def reset_state(self):
        self.human_side = RED
        self.sims = 200
        self.train = True
        self.record = []
        self.positions = []
        self.finished = False
        self.ingested = False
        self.archived = False
        self.opponent = "当前网络"
        self.opp_iter = 0
        self.winner = None
        self.reason = None
        self.net = None

    def _snapshot_net(self, side):
        cfg = self.t.cfg
        net = Net(cfg["channels"], cfg["blocks"], in_planes=17, value_tanh=True)
        with self.t.train_lock:
            sd = {k: v.detach().cpu() for k, v in self.t.agents[side].net.state_dict().items()}
        net.load_state_dict(sd)
        return net.eval()

    # ------------------------------------------------------------ 动作
    def new(self, side, sims, train, snapshot=None):
        """snapshot=None 表示对战当前网络；否则对战第 snapshot 轮的历史快照（不计入训练）。"""
        with self.lock:
            self.reset_state()
            self.seq += 1
            self.human_side = RED if side == RED else BLACK
            self.sims = max(1, min(int(sims), 3000))
            if snapshot is None:
                self.train = bool(train)
                self.net = self._snapshot_net(-self.human_side)
                self.opponent = f"当前网络（第 {self.t.iteration} 轮）"
                self.opp_iter = self.t.iteration
            else:
                snapshot = int(snapshot)
                self.train = False   # 旧网络的搜索结果不该拿来教新网络
                self.net = load_pair(self.t.ladder.snap_path(snapshot), self.t.cfg)[-self.human_side]
                self.opponent = f"第 {snapshot} 轮快照"
                self.opp_iter = snapshot
            cfg = self.t.cfg
            self.game = Game(cfg["max_plies"], cfg["no_capture"])
            if self.game.side != self.human_side:
                self._ai_move()
            return self.state()

    def human_move(self, m):
        with self.lock:
            g = self.game
            if g is None or self.finished or g.side != self.human_side:
                return self.state(error="现在不是你走")
            legal = g.legal_moves()
            if m not in legal:
                return self.state(error="不合法的着法")
            pi = np.zeros(len(legal), np.float32)
            pi[legal.index(m)] = 1.0
            self.positions.append((np.array(g.board, np.int8), g.side, g.ply, g.no_capture,
                                   np.array(legal, np.int16), pi, m, 0.0))
            rec = {"m": m, "n": notation(g.board, m), "s": g.side, "nl": len(legal), "human": True}
            self._push(m, rec)
            if not self.finished:
                self._ai_move()
            return self.state()

    def undo(self):
        """悔棋：退回到上一次轮到人走的局面。"""
        with self.lock:
            if self.game is None:
                return self.state()
            if self.finished:
                return self.state(error="对局已经结束，不能悔棋")
            n = len(self.record)
            # 找到最后一步“人走的棋”，退到它之前
            idx = max((i for i, r in enumerate(self.record) if r.get("human")), default=None)
            if idx is None:
                return self.state(error="没有可以悔的棋")
            keep = idx
            moves = [r["m"] for r in self.record[:keep]]
            self.record = self.record[:keep]
            self.positions = self.positions[:keep]
            cfg = self.t.cfg
            g = Game(cfg["max_plies"], cfg["no_capture"])
            for m in moves:
                g.push(m)
            self.game = g
            self.finished, self.winner, self.reason = False, None, None
            assert n > keep
            return self.state()

    def resign(self):
        """弃局：直接认输，记为 AI 胜。"""
        with self.lock:
            if self.game is not None and not self.finished:
                self._finish(-self.human_side, "弃局")
            return self.state()

    def offer_draw(self):
        """提和：AI 搜索当前局面，按自己的评估决定是否接受。"""
        with self.lock:
            g = self.game
            if g is None or self.finished:
                return self.state(error="对局已经结束")
            root = self._search(max(self.sims, 32))
            q = float(root.W.sum() / root.Nsum) if root.Nsum else float(root.v)
            ai_value = q if g.side != self.human_side else -q    # 换算成 AI 自己的视角
            accepted = ai_value <= DRAW_ACCEPT
            if accepted:
                self._finish(0, "议和")
            st = self.state()
            st["draw"] = {"accepted": accepted, "ai_value": round(ai_value, 3), "threshold": DRAW_ACCEPT}
            return st

    def set_sims(self, sims):
        with self.lock:
            self.sims = max(1, min(int(sims), 3000))
            return self.state()

    # ------------------------------------------------------------ 内部
    def _search(self, sims):
        """在当前局面搜索 sims 次（进度条可见）。"""
        cfg = self.t.cfg
        p = self.progress
        p.update(active=True, done=0, total=sims, t0=time.time())

        def report(done):
            p["done"] = done
        try:
            return search(self.net, self.game, sims, cfg["c_puct"], cfg["fpu"], progress=report)
        finally:
            p["active"] = False

    def _ai_move(self):
        g = self.game
        root = self._search(self.sims)
        k = int(np.argmax(root.N))
        pos, rec = describe_root(g, root, k)
        self.positions.append(pos)
        self._push(pos[6], rec)

    def _push(self, m, rec):
        g = self.game
        cap = g.push(m)
        rec["cap"], rec["mat"], rec["chk"] = cap, g.material(), g.in_check()
        self.record.append(rec)
        done, winner, reason = g.status()
        if done:
            self._finish(winner, reason)

    def _finish(self, winner, reason):
        self.finished, self.winner, self.reason = True, winner, reason
        if not self.archived:   # 不管是否计入训练，人机对局都存档
            self.archived = True
            st = self.state()["game"]
            self.t.archive.write("human", dict(st, time=time.time(), human_side=self.human_side, sims=self.sims,
                                               train=self.train, opponent=self.opponent))
        if self.train and not self.ingested and self.positions:
            self.ingested = True
            self.t.ingest_human(self.positions, winner, self.record, self.human_side, reason)

    def progress_state(self):
        p = self.progress
        return {"active": p["active"], "done": p["done"], "total": p["total"],
                "elapsed": round(time.time() - p["t0"], 2) if p["active"] else 0.0}

    def state(self, error=None):
        g = self.game
        if g is None:
            return {"active": False}
        human = "你"
        game = {"id": "play", "gid": f"play-{self.seq}", "label": "人机对弈", "iter": self.opp_iter,
                "winner": self.winner, "reason": self.reason, "plies": g.ply, "moves": self.record,
                "red": human if self.human_side == RED else "AI", "black": human if self.human_side == BLACK else "AI"}
        your_turn = not self.finished and g.side == self.human_side
        return {"active": True, "human_side": self.human_side, "sims": self.sims, "train": self.train,
                "opponent": self.opponent,
                "finished": self.finished, "winner": self.winner, "reason": self.reason,
                "your_turn": your_turn, "in_check": g.in_check() if not self.finished else False,
                "legal": g.legal_moves() if your_turn else [], "ingested": self.ingested,
                "game": game, "error": error}

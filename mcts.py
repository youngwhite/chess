"""AlphaZero 式蒙特卡洛树搜索 + 多进程自我对弈。

- 红、黑两个 AI 各有一棵自己的搜索树、用自己的网络评估叶子（包括替对手的走法打分）。
- 每个 worker 进程同时推进若干盘棋（slots），每次模拟把所有棋的叶子凑成一批送进网络，
  减少 Python 和推理开销。
- 走完一步后，双方的树都沿实际走法下移，复用已经算过的子树。
"""
import json
import math
import os
import random
import time

import numpy as np
import torch

from model import Net, arch_of, encode, net_from_state
from xiangqi import BLACK, RED, Game, notation


class Node:
    __slots__ = ("moves", "P", "N", "W", "Nsum", "children", "expanded", "terminal", "tv", "v")

    def __init__(self):
        self.expanded = False
        self.terminal = False
        self.children = {}
        self.Nsum = 0
        self.v = 0.0

    def expand(self, moves, priors, value):
        self.moves = moves
        self.P = priors
        self.N = np.zeros(len(moves), np.float32)
        self.W = np.zeros(len(moves), np.float32)
        self.v = value
        self.expanded = True

    def select(self, c_puct, fpu):
        # Q 都是站在本节点走子方的角度；没访问过的着法用 “本节点估值 − fpu” 作为初始 Q
        q = np.where(self.N > 0, self.W / np.maximum(self.N, 1), self.v - fpu)
        u = c_puct * self.P * math.sqrt(self.Nsum + 1) / (1 + self.N)
        return int(np.argmax(q + u))

    def add_noise(self, alpha, eps):
        if len(self.moves) > 1:
            self.P = (1 - eps) * self.P + eps * np.random.dirichlet([alpha] * len(self.moves)).astype(np.float32)


def leaf_status(g):
    """叶子终局判定，返回走子方视角的价值；未结束返回 None。"""
    if not g.legal_moves():
        return -1.0
    rep = g.repetition()
    if rep:
        return float(rep[0] * g.side)   # 长将：被将的一方（此刻走子方）胜 → +1；重复判和 → 0
    if g.ply >= g.max_plies or g.no_capture >= g.no_capture_limit:
        return 0.0
    return None


class Slot:
    def __init__(self, cfg):
        self.game = Game(cfg["max_plies"], cfg["no_capture"])
        self.roots = {RED: Node(), BLACK: Node()}
        self.positions = []   # 训练样本：每步一个
        self.record = []      # 给网页的逐步分析
        self.start = time.time()
        self.fast = False     # 这一步是否快速推演


class SelfPlay:
    def __init__(self, nets, cfg, n_slots, gid_prefix, refill=True, infer=None):
        self.nets = nets
        self.infer = infer     # 不为 None 时，网络评估交给集中推理服务（infer.py）
        self.device = next(nets[RED].parameters()).device if nets else None
        self.cfg = cfg
        self.refill = refill   # False：每个位置只下一盘（评测用，避免只统计先结束的短对局）
        self.slots = [Slot(cfg) for _ in range(n_slots)]
        self.gid_prefix = gid_prefix
        self.counter = 0
        self.gids = [self._new_gid() for _ in self.slots]

    def _new_gid(self):
        self.counter += 1
        return f"{self.gid_prefix}-{self.counter}"

    # -------------------------------------------------------------- 网络评估
    def evaluate(self, owner, games):
        """用 owner 方的网络评估一批局面，返回 [(legal_moves, priors)], values。"""
        if self.infer is not None:
            return self.infer(owner, games)
        obs = np.stack([encode(g, side_plane=True) for g in games])
        with torch.no_grad():
            logits, v = self.nets[owner](torch.from_numpy(obs).to(self.device))
        logits, v = logits.cpu().numpy(), v.cpu()
        out = []
        for k, g in enumerate(games):
            legal = np.array(g.legal_moves(), np.int64)
            lg = logits[k, legal]
            lg = np.exp(lg - lg.max())
            out.append((legal, (lg / lg.sum()).astype(np.float32)))
        return out, v.numpy().tolist()

    def _expand_batch(self, items):
        """items: [(owner, node, game, path)]；按网络分组评估、展开并回传价值。"""
        for owner in (RED, BLACK):
            grp = [it for it in items if it[0] == owner]
            if not grp:
                continue
            pri, vals = self.evaluate(owner, [it[2] for it in grp])
            for (_, node, _, path), (legal, p), v in zip(grp, pri, vals):
                node.expand(legal, p, v)
                backup(path, v)

    # -------------------------------------------------------------- 走一步
    def step(self):
        """每盘棋各走一步，返回结束的对局列表。"""
        cfg = self.cfg
        sims = cfg["sims"]
        fast_prob, fast_sims = cfg.get("fast_prob", 0.0), min(cfg.get("fast_sims", 16), sims)
        # 1) 确保根节点已展开；每盘棋决定这一步快推还是完整推演，完整推演才加探索噪声
        pending = []
        active = [s for s in self.slots if s is not None]
        for s in active:
            root = s.roots[s.game.side]
            if not root.expanded:
                pending.append((s.game.side, root, s.game, []))
        self._expand_batch(pending)
        for s in active:
            s.fast = fast_prob > 0 and random.random() < fast_prob
            if not s.fast:
                s.roots[s.game.side].add_noise(cfg["dir_alpha"], cfg["dir_eps"])
        # 2) 模拟：快推的棋推完 fast_sims 轮就不再参与这一步后面的模拟
        for i in range(sims):
            if i == fast_sims:
                active = [s for s in active if not s.fast]
                if not active:
                    break
            leaves = []
            for s in active:
                owner = s.game.side
                node = s.roots[owner]
                g = s.game.copy()
                path = []
                while node.expanded and not node.terminal:
                    i = node.select(cfg["c_puct"], cfg["fpu"])
                    m = int(node.moves[i])
                    path.append((node, i))
                    g.push(m)
                    child = node.children.get(m)
                    if child is None:
                        child = Node()
                        node.children[m] = child
                    node = child
                if node.terminal:
                    backup(path, node.tv)
                    continue
                tv = leaf_status(g)
                if tv is not None:
                    node.terminal, node.tv = True, tv
                    backup(path, tv)
                    continue
                leaves.append((owner, node, g, path))
            self._expand_batch(leaves)
        # 3) 选着、记录、落子
        finished = []
        for idx, s in enumerate(self.slots):
            if s is None:
                continue
            g, side = s.game, s.game.side
            root = s.roots[side]
            visits = root.N
            total = visits.sum()
            if g.ply < cfg["temp_plies"]:
                k = int(np.random.choice(len(visits), p=visits / total))
            else:
                k = int(np.argmax(visits))
            m = int(root.moves[k])
            pos, rec = describe_root(g, root, k)
            if s.fast:        # 快推的步：不当策略学习目标（pi 记为 None），网页上标出来
                pos = pos[:5] + (None,) + pos[6:]
                rec["fast"] = True
            s.positions.append(pos)
            s.record.append(rec)
            cap = g.push(m)
            rec = s.record[-1]
            rec["cap"], rec["mat"], rec["chk"] = cap, g.material(), g.in_check()
            for sd in (RED, BLACK):
                nxt = s.roots[sd].children.get(m)
                s.roots[sd] = nxt if nxt is not None else Node()
            done, winner, reason = g.status()
            if done:
                finished.append({"gid": self.gids[idx], "winner": winner, "reason": reason, "plies": g.ply,
                                 "positions": s.positions, "moves": s.record, "game_moves": list(g.moves),
                                 "seconds": time.time() - s.start})
                if self.refill:
                    self.slots[idx] = Slot(cfg)
                    self.gids[idx] = self._new_gid()
                else:
                    self.slots[idx] = None
        return finished

    def discard(self):
        """作废所有没下完的棋（训练暂停时调用），返回作废的盘数。新开的棋用新编号。"""
        n = sum(1 for s in self.slots if s is not None and s.game.ply > 0)
        if n:
            self.slots = [Slot(self.cfg) for _ in self.slots]
            self.gids = [self._new_gid() for _ in self.slots]
        return n

    def done(self):
        return all(s is None for s in self.slots)

    def live(self, idx=0):
        s = self.slots[idx]
        return {"gid": self.gids[idx], "moves": s.record, "plies": s.game.ply}


def describe_root(g, root, k):
    """根节点搜索完、选了第 k 个着法后：返回 (训练样本, 网页记录)。"""
    visits = root.N
    pi = (visits / max(visits.sum(), 1)).astype(np.float32)
    q = float(root.W.sum() / max(root.Nsum, 1))
    m = int(root.moves[k])
    pos = (np.array(g.board, np.int8), g.side, g.ply, g.no_capture, root.moves.astype(np.int16), pi, m, q)
    order = np.argsort(-visits)[:5]
    rec = {
        "m": m, "n": notation(g.board, m), "s": g.side, "nl": len(root.moves),
        "v": round(q, 3), "nv": round(float(root.v), 3), "sims": int(root.Nsum),
        "p": round(float(pi[k]), 4), "pr": round(float(root.P[k]), 4),
        "c": [[int(root.moves[j]), notation(g.board, int(root.moves[j])),
               round(float(pi[j]), 4), round(float(root.P[j]), 4)] for j in order],
    }
    return pos, rec


def net_eval(net, g):
    """单个局面评估：返回 (合法着法, 先验概率, 价值)。"""
    obs = encode(g, side_plane=True)[None]
    with torch.no_grad():
        logits, v = net(torch.from_numpy(obs))
    legal = np.array(g.legal_moves(), np.int64)
    lg = logits[0].numpy()[legal]
    lg = np.exp(lg - lg.max())
    return legal, (lg / lg.sum()).astype(np.float32), float(v[0])


def search(net, game, sims, c_puct=1.5, fpu=0.2, progress=None):
    """单盘棋的 MCTS（人机对弈用，不加噪声）。返回根节点。progress(已完成次数) 用于进度条。"""
    root = Node()
    root.expand(*net_eval(net, game))
    for _ in range(sims):
        node, g, path = root, game.copy(), []
        while node.expanded and not node.terminal:
            i = node.select(c_puct, fpu)
            m = int(node.moves[i])
            path.append((node, i))
            g.push(m)
            node = node.children.setdefault(m, Node())
        if node.terminal:
            backup(path, node.tv)
            continue
        tv = leaf_status(g)
        if tv is not None:
            node.terminal, node.tv = True, tv
            backup(path, tv)
            continue
        legal, pri, v = net_eval(net, g)
        node.expand(legal, pri, v)
        backup(path, v)
        if progress is not None:
            progress(root.Nsum)
    return root


def backup(path, v):
    """v 为叶子走子方视角，沿路径向上交替取反。"""
    for node, i in reversed(path):
        v = -v
        node.N[i] += 1
        node.W[i] += v
        node.Nsum += 1


# ------------------------------------------------------------------ worker 进程
def load_weights(nets, path, current, make=None):
    """weights.pt 更新了就重新加载。make(state_dict) -> 网络：网络结构变了（渐进式扩网络）时用它重建。"""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return current
    if st.st_mtime == current:
        return current
    try:
        ck = torch.load(path, map_location="cpu")
    except Exception:
        return current  # 文件正在写入，下次再试
    for sd, key in ((RED, "red"), (BLACK, "black")):
        if arch_of(ck[key]) != arch_of(nets[sd].state_dict()):
            nets[sd] = (make or net_from_state)(ck[key])   # 原地替换字典里的网络，SelfPlay 持有同一个字典
        else:
            nets[sd].load_state_dict(ck[key])
    return st.st_mtime


def worker_main(wid, cfg, weights_path, out_q, run_ev, stop_ev, infer_qs=None):
    torch.set_num_threads(1)
    seed = (os.getpid() * 7919 + int(time.time())) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if infer_qs is not None:   # 集中推理：本进程不持有网络，只跑搜索
        from infer import InferClient
        nets, infer = None, InferClient(wid, infer_qs[0], infer_qs[1], stop_ev)
    else:
        infer = None
        dev = torch.device(cfg.get("worker_device", "cpu"))
        if dev.type == "cuda":   # 统一内存的机器上一定要给每个进程设显存上限
            torch.cuda.set_per_process_memory_fraction(cfg.get("worker_mem_frac", 0.02))
        nets = {sd: Net(cfg["channels"], cfg["blocks"], in_planes=17, value_tanh=True).to(dev).eval()
                for sd in (RED, BLACK)}
    make = None if nets is None else (lambda sd: net_from_state(sd).to(dev).eval())
    mtime = load_weights(nets, weights_path, None, make) if nets else None
    sp = SelfPlay(nets, cfg, cfg["slots_per_worker"], f"w{wid}", infer=infer)
    last_live = 0.0
    cfg_path = os.path.join(os.path.dirname(weights_path), "live_cfg.json")
    cfg_mtime = None
    parent = os.getppid()
    while not stop_ev.is_set():
        if os.getppid() != parent:      # 主进程已经不在了（被强行结束）：自己退出，不留残留进程
            return
        if not run_ev.is_set():
            n = sp.discard()        # 训练暂停：没下完的棋作废，恢复后从新开局下
            if n:
                out_q.put(("discard", wid, n))
            run_ev.wait(0.5)
            continue
        if nets:
            mtime = load_weights(nets, weights_path, mtime, make)
        try:   # 网页上调的参数（例如模拟次数）会写进 live_cfg.json
            cm = os.stat(cfg_path).st_mtime
            if cm != cfg_mtime:
                with open(cfg_path) as f:
                    cfg.update(json.load(f))
                cfg_mtime = cm
        except (FileNotFoundError, ValueError):
            pass
        t0 = time.time()
        finished = sp.step()
        plies = len(sp.slots)
        for f in finished:
            out_q.put(("game", wid, f))
        out_q.put(("plies", wid, plies, time.time() - t0))
        if wid == 0 and time.time() - last_live > 0.25:    # 实时对局：网页 0.4 秒取一次
            out_q.put(("live", wid, sp.live(0)))
            last_live = time.time()

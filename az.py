"""AlphaZero 式训练：多进程 MCTS 自我对弈 + 回放池 + 监督式更新。

数据流：
    worker 进程 (CPU, 各自持有红黑两网络副本，跑 MCTS)
        └─ 每盘结束 → 队列 → 主进程回放池
    主进程 (MPS/GPU) 每攒够 train_every 个新局面 → 两个网络各训练若干步 → 写 weights.pt
        └─ worker 发现 weights.pt 更新后自动加载

两个 AI 的训练目标（各自独立）：
    - 自己走的局面：策略目标 = 自己 MCTS 的访问分布（搜索比直觉更强，网络向搜索学习）
    - 对手走的局面：策略目标 = 对手实际走的那步（学习预测对手，搜索时用来给对手着法打分）
    - 价值目标：终局结果（走子方视角，胜 +1 / 负 −1 / 和 0）
"""
import collections
import multiprocessing as mp
import os
import queue
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from archive import Archive, compact_moves
from anchor import AnchorBoard
from elo import Ladder, arena_main
from infer import server_main
from mcts import worker_main
from model import encode_batch
from trainer import DEFAULT_CFG, Trainer
from xiangqi import BLACK, N_ACTIONS, RED

# 红黑镜像：第 r 行 ↔ 第 9−r 行（列不变），棋子红黑对调。象棋规则对这个变换完全对称，
# 镜像后的局面和原局面是同一个局面，只是轮到另一种颜色走，着法也按格子一一对应。
MIRROR_SQ = np.array([(9 - sq // 9) * 9 + sq % 9 for sq in range(90)], np.int64)
MIRROR_MOVE = (MIRROR_SQ[:, None] * 90 + MIRROR_SQ[None, :]).reshape(-1)   # move = from*90+to


def mirror_board(board):
    return -np.asarray(board).reshape(10, 9)[::-1].reshape(90)

AZ_CFG = dict(
    DEFAULT_CFG,
    side_plane=True, value_tanh=True,
    lr=1e-3, weight_decay=1e-4,
    sims=64,                 # 每步模拟次数
    c_puct=1.5, fpu=0.2,
    dir_alpha=0.3, dir_eps=0.25,
    temp_plies=30,           # 前 30 步按访问次数比例随机选，之后选访问最多的
    workers=max(2, (os.cpu_count() or 4) - 4),
    slots_per_worker=8,
    buffer_size=300_000,
    min_buffer=8192,
    train_every=4096,        # 每攒多少个新局面训练一次（= 一轮）
    batch=256,
    replay_ratio=4,          # 每个新局面平均被训练几次
    opp_weight=0.5,          # 对手局面只有实际着法（快推的步）时，“预测对手走法”的权重
    opp_pi_weight=1.0,       # 对手局面有搜索结果时，按它的完整着法分布学的权重（两个网络都学到对方的经验）
    mirror_prob=0.5,         # 红黑镜像：训练样本有这么大概率上下翻转、红黑对调，红方的经验当黑方的用，反之亦然
    td_lambda=0.9,           # 事后回顾的折扣：1 = 只看最终胜负，越小越信任“几步后的判断”
    eval_every=5,
    eval_games=16,
    save_every=5,
    human_repeat=4,          # 人机对局在回放池里放几份（人下的棋很少，放大它的影响）
    human_learn_steps=16,    # 训练没开时（例如绿色版只用来下棋），下完一盘计入训练的棋就马上学几步（每个网络），再存档；
                             # 人赢了的那盘学两倍步数：AI 输掉的套路要尽快补上，免得同一招一直能赢
    human_learn_lr=1e-4,     # 这几步用的学习率（比自我对弈训练大，改得快）
    human_learn_batch=64,    # 这几步的批次大小（小一点，CPU 上也只要十几秒；学的时候开新对局要等它学完）
    freeze_red=False,        # 冻结：该方只下棋、不学习
    freeze_black=False,
    elo_every=20,            # 每多少轮做一次 Elo 天梯测试
    elo_arenas=2,            # 天梯竞技场进程数
    # Elo 走平时的应对：最新快照比 plateau_window 轮前的快照涨幅不显著（< 1 个标准误），连续 plateau_checks 次
    # 就算走平。走平时按顺序：① 学习率乘 lr_decay（每个网络大小最多降 lr_drops_max 次）；② 按 grow_plan 扩大网络
    # （保持函数不变地加宽 / 加深，沿用当前学习率并预热 grow_warmup 步）；③ 扩到最后一档还走平就暂停并存档。
    plateau_window=1000,     # 0 = 关闭
    # 走平判断用哪种分数："anchor" = 锚点化 Elo（anchor.py，和一组冻结的历史快照对战，刻度固定，推荐）；
    # "ladder" = 天梯 Elo（只和最近几个快照比，分差会被放大）。锚点还不到 3 个时自动退回天梯。
    plateau_source="anchor",
    anchor_every=500,        # 每多少轮拿快照和锚点对战一次
    anchor_games=10,         # 和每个锚点每种执色下几盘
    anchor_active=6,         # 每次和最强的几个锚点对战
    anchor_promote=0.75,     # 打赢最强锚点达到这个得分率，就升为新锚点（刻度随棋力往上延伸）
    anchors_init="200,500,1500,3000,5000,7000,9000",   # 还没有锚点时，从这些轮次的快照里挑现成的当锚点
    plateau_checks=3,
    lr_base=1e-3,
    lr_decay=0.3,
    lr_drops_max=1,
    grow_plan="64x8,128x8,128x16",   # 通道 x 残差块；加宽只支持整数倍
    # 扩网络后学习率从 0 线性升回当前学习率的训练步数（每轮约 64 步，3000 步 ≈ 47 轮）。
    # 曾经扩完把学习率重置成 lr_base=1e-3、只预热 200 步，锚点化 Elo 随后掉了约 300 分，所以改成沿用当前学习率。
    grow_warmup=3000,
    # 以下是训练过程中的状态，跟着存档走
    lr_drops=0,              # 当前网络大小下已经降过几次学习率
    plateau_last_action=0,   # 最近一次应对（降学习率 / 扩网络）发生在第几轮
    warmup_left=0,
    elo_sims=32,             # 天梯对局每步模拟次数
    elo_games=8,             # 每个对手、每种执色下几盘（一个对手共 16 盘）
    elo_opponents=3,         # 每次和几个历史快照对战
    elo_pool=0,              # 最多保留多少个快照文件；0 = 全部永久保留，便于日后分析
    full_ckpt_every=500,     # 每多少轮存一份含优化器状态的完整存档（可从该点继续训练）
    detail_every=10,         # 每多少盘自我对弈额外存一份完整分析记录
    # 快慢推演（KataGo 的 playout cap randomization）：大部分步只浅推几轮、快速走掉，
    # 只有完整推演的那些步拿来当策略学习目标。自我对弈快 2 倍多，棋力几乎不受影响。
    fast_prob=0.75,          # 每步有多大概率用快速推演；0 = 关闭，每步都完整推演
    fast_sims=16,            # 快速推演的轮数
)

# 可以在网页上实时调整的参数：名称 → (类型, 最小, 最大, 说明)
LIVE_PARAMS = {
    "sims": (int, 8, 1600, "每步推演轮数：每轮设想一种走法往下推几步再评估；越多看得越深、棋越强，自我对弈越慢"),
    "fast_prob": (float, 0.0, 0.95, "快速推演比例：这么多比例的步只浅推几轮就走（不拿来学策略），自我对弈更快；0 = 每步都完整推演"),
    "fast_sims": (int, 4, 400, "快速推演的轮数"),
    "temp_plies": (int, 0, 120, "前多少步按访问比例随机选着，增加开局多样性"),
    "c_puct": (float, 0.1, 6.0, "探索系数：越大越愿意尝试网络不看好的着法"),
    "dir_eps": (float, 0.0, 1.0, "根节点噪声比例：自我对弈的探索力度"),
    "lr": (float, 1e-5, 1e-2, "学习率"),
    "td_lambda": (float, 0.0, 1.0, "事后回顾 λ：1 = 只看最终胜负，越小越信任几步后的判断"),
    "opp_weight": (float, 0.0, 2.0, "对手局面只有实际着法时，学习“预测对手走法”的权重"),
    "opp_pi_weight": (float, 0.0, 2.0, "对手局面按对方的完整搜索结果学的权重：两个网络都学到对方的经验"),
    "mirror_prob": (float, 0.0, 1.0, "红黑镜像的比例：样本上下翻转、红黑对调，红黑双方的经验互通；0 = 不镜像"),
    "replay_ratio": (int, 1, 16, "每个新局面平均被训练几次"),
    "human_repeat": (int, 1, 32, "人机对局在回放池里的份数"),
    "human_learn_steps": (int, 0, 200, "训练没开时，下完一盘计入训练的人机对局就马上学几步；0 = 不学，等开始训练再说"),
    "freeze_red": (bool, None, None, "冻结 AI 棋手 A（执红）的学习：只下棋不学习"),
    "freeze_black": (bool, None, None, "冻结 AI 棋手 B（执黑）的学习：只下棋不学习"),
    "plateau_window": (int, 0, 50000, "Elo 走平检测：和多少轮之前的快照比；0 = 关闭（不降学习率、不扩网络、不暂停）"),
    "plateau_checks": (int, 1, 50, "连续多少次测评都没显著上涨就算走平（走平时依次：降学习率 → 扩网络 → 暂停）"),
    "anchor_every": (int, 50, 20000, "每多少轮拿快照和固定锚点对战一次（锚点化 Elo，走平判断用它）"),
    "elo_every": (int, 5, 5000, "每多少轮测一次 Elo 天梯：存一个快照并和历史快照对战；训练很快时调大，免得测评跟不上"),
}
WORKER_KEYS = ("sims", "temp_plies", "c_puct", "dir_eps", "fast_prob", "fast_sims")


def hindsight_targets(sides, qs, winner, lam):
    """事后回顾：从终局往回算每个局面的价值目标（走子方视角）。

    G_last = 终局结果；G_t = −[(1−λ)·q_{t+1} + λ·G_{t+1}]
    q_{t+1} 是下一步对手搜索时的评估。λ=1 时退化为“所有局面都用最终胜负”；
    λ 越小，越依赖“几步之后的判断”，离终局很远的局面不会被最终结果的偶然性主导。
    """
    n = len(sides)
    out = [0.0] * n
    if n == 0:
        return out
    out[-1] = 0.0 if winner == 0 else (1.0 if winner == sides[-1] else -1.0)
    for t in range(n - 2, -1, -1):
        out[t] = -((1 - lam) * qs[t + 1] + lam * out[t + 1])
    return out


class Replay:
    """环形回放池；红黑两个 AI 共用同一份对局数据，只是策略目标不同。"""

    def __init__(self, size):
        self.size = size
        self.data = []
        self.pos = 0

    def add(self, item):
        if len(self.data) < self.size:
            self.data.append(item)
        else:
            self.data[self.pos] = item
            self.pos = (self.pos + 1) % self.size

    def __len__(self):
        return len(self.data)

    def sample(self, n):
        return [self.data[i] for i in np.random.randint(len(self.data), size=n)]


class AZTrainer(Trainer):
    algo = "mcts"
    DEFAULTS = AZ_CFG
    LIVE_KEYS = tuple(LIVE_PARAMS)
    STATE_KEYS = ("lr_drops", "plateau_last_action", "warmup_left")   # 不在网页上调、但要跟着存档走

    def __init__(self, run_dir="runs/az", device="auto", cfg=None):
        super().__init__(run_dir=run_dir, device=device, cfg=cfg)
        self.ctx = mp.get_context("spawn")
        self.running = self.ctx.Event()     # 与 worker 共享的“运行中”开关
        self.stop_ev = self.ctx.Event()
        self.q = self.ctx.Queue()
        self.weights_path = os.path.join(self.run_dir, "weights.pt")
        self.replay = Replay(self.cfg["buffer_size"])
        self.new_positions = 0
        self.window = []                      # 本轮完成的对局
        self.speed = collections.deque()      # (time, plies)
        self.procs = []
        if cfg:   # 命令行显式给的参数优先于存档里保存的参数
            self.cfg.update(cfg)
        self.train_lock = __import__("threading").Lock()
        self.ladder = Ladder(self.run_dir, self.cfg)
        self.anchor = AnchorBoard(self.run_dir)
        self.archive = Archive(self.run_dir)
        self.elo_q = self.ctx.Queue()
        self.human_games = 0
        self.events = collections.deque(maxlen=50)   # 人为操作日志，显示在网页上
        self.discard_pending = 0                     # 暂停时作废的未完成对局（汇总后记一条日志）
        self.discarded_total = 0
        for ag in self.agents.values():
            for g in ag.opt.param_groups:
                g["lr"] = self.cfg["lr"]

    # -------------------------------------------------------------- 进程管理
    def write_weights(self):
        ck = {sd_key: {k: v.detach().cpu() for k, v in self.agents[sd].net.state_dict().items()}
              for sd, sd_key in ((RED, "red"), (BLACK, "black"))}
        tmp = self.weights_path + ".tmp"
        torch.save(ck, tmp)
        os.replace(tmp, self.weights_path)

    def write_live_cfg(self):
        import json
        tmp = os.path.join(self.run_dir, "live_cfg.json.tmp")
        with open(tmp, "w") as f:
            json.dump({k: self.cfg[k] for k in WORKER_KEYS}, f)
        os.replace(tmp, os.path.join(self.run_dir, "live_cfg.json"))

    def log_event(self, text):
        ev = {"time": time.time(), "iter": self.iteration, "text": text}
        self.events.append(ev)
        self.archive.write("events", ev)

    # -------------------------------------------------------------- 人为控制
    def update_cfg(self, changes):
        applied = {}
        for k, v in changes.items():
            if k not in LIVE_PARAMS:
                continue
            typ, lo, hi, _ = LIVE_PARAMS[k]
            v = (v in (True, "true", "1", 1)) if typ is bool else typ(v)
            if lo is not None:
                v = max(lo, min(hi, v))
            if self.cfg.get(k) != v:
                applied[k] = v
                self.cfg[k] = v
        if "lr" in applied:
            for ag in self.agents.values():
                for g in ag.opt.param_groups:
                    g["lr"] = applied["lr"]
        if any(k in WORKER_KEYS for k in applied):
            self.write_live_cfg()
        if applied:
            self.log_event("调整参数：" + "，".join(f"{k} = {v}" for k, v in applied.items()))
        return applied

    def snapshots(self):
        out = []
        for name in sorted(os.listdir(self.run_dir)):
            if name.startswith("ckpt_") and name.endswith(".pt"):
                p = os.path.join(self.run_dir, name)
                out.append({"name": name, "size": os.path.getsize(p), "mtime": os.path.getmtime(p)})
        return out[::-1]

    def snapshot(self, tag="manual"):
        name = f"ckpt_{tag}_{self.iteration:05d}_{int(time.time())}.pt"
        with self.train_lock:
            torch.save(self.checkpoint_dict(), os.path.join(self.run_dir, name))
        self.log_event(f"保存快照 {name}")
        return name

    def restore(self, name, sides=("red", "black")):
        """把指定方的网络回滚到快照（迭代计数和曲线继续往后记，方便对比回滚前后）。"""
        p = os.path.join(self.run_dir, os.path.basename(name))
        ck = torch.load(p, map_location=self.device)
        with self.train_lock:
            for side, key in ((RED, "red"), (BLACK, "black")):
                if key in sides:
                    self.agents[side].net.load_state_dict(ck[key]["net"])
                    self.agents[side].opt.load_state_dict(ck[key]["opt"])
                    for g in self.agents[side].opt.param_groups:
                        g["lr"] = self.cfg["lr"]
            self.write_weights()
        who = "、".join({"red": "AI 棋手 A", "black": "AI 棋手 B"}[s] for s in sides)
        self.log_event(f"{who}回滚到快照 {os.path.basename(name)}（第 {ck['iteration']} 轮）")

    def ingest_human(self, positions, winner, record, human_side, reason):
        """人机对局计入训练：价值目标用最终胜负，按 human_repeat 放大。"""
        sides = [p[1] for p in positions]
        targets = hindsight_targets(sides, [0.0] * len(sides), winner, 1.0)
        for _ in range(self.cfg["human_repeat"]):
            for p, z in zip(positions, targets):
                board, side, ply, nocap, moves, pi, action, _ = p
                self.replay.add((board, side, ply, nocap, moves, pi, action, z))
        self.new_positions += len(positions)
        self.human_games += 1
        for r, z in zip(record, targets):
            r["z"] = round(z, 3)
        res = "和棋" if winner == 0 else ("人胜" if winner == human_side else "AI 胜")
        self._add_sample({"gid": f"human-{self.human_games}", "label": "人机对弈", "iter": self.iteration,
                          "winner": winner, "reason": reason, "plies": len(record), "moves": list(record),
                          "red": "人" if human_side == RED else "AI", "black": "人" if human_side == BLACK else "AI"})
        self.log_event(f"人机对局计入训练（人执{'红' if human_side == RED else '黑'}，{res}，{len(record)} 步 × {self.cfg['human_repeat']} 份）")
        if not self.running.is_set() and self.cfg.get("human_learn_steps", 0) > 0:
            fresh = [(b, s, pl, nc, mv, pi, a, z) for (b, s, pl, nc, mv, pi, a, _), z in zip(positions, targets)]
            import threading
            threading.Thread(target=self.learn_from_human, args=(fresh, winner == human_side),
                             daemon=True).start()

    def learn_from_human(self, fresh, human_won=False):
        """训练没开时（例如绿色版只用来下棋）：下完一盘就拿这盘棋马上学几步，再存档。
        每个批次一半是这盘棋的局面、一半是回放池里的旧局面，免得只盯着这一盘学偏。"""
        class Mix:
            def __init__(self, a, b):
                self.a, self.b = a, b

            def sample(self, n):
                k = n if not len(self.b) else n // 2
                out = [self.a[i] for i in np.random.randint(len(self.a), size=k)]
                return out + (self.b.sample(n - k) if n > k else [])
        steps = self.cfg["human_learn_steps"] * (2 if human_won else 1)
        t0 = time.time()
        try:
            mix = Mix(fresh, self.replay)
            with self.train_lock:
                for side, key in ((RED, "red"), (BLACK, "black")):
                    if self.cfg["freeze_" + key]:
                        continue
                    groups = self.agents[side].opt.param_groups
                    saved = [g["lr"] for g in groups]
                    for g in groups:
                        g["lr"] = self.cfg.get("human_learn_lr", saved[0])
                    try:
                        self.train_agent(side, steps, source=mix, batch=self.cfg.get("human_learn_batch"))
                    finally:
                        for g, lr in zip(groups, saved):
                            g["lr"] = lr
                self.write_weights()
            self.save()
            self.log_event(f"训练没开：拿刚才这盘棋学了 {steps} 步（每个网络{'，你赢了这盘，加倍' if human_won else ''}），"
                           f"用时 {time.time() - t0:.1f} 秒，已存档")
        except Exception as e:
            self.log_event(f"拿刚才这盘棋学习时出错：{e}")

    def elo_snapshot(self, manual=False):
        """存一个天梯快照并派发对战任务给竞技场进程。"""
        if self.iteration in self.ladder.snaps and self.ladder.snaps[self.iteration]:
            return []
        with self.train_lock:
            red = {k: v.detach().cpu() for k, v in self.agents[RED].net.state_dict().items()}
            black = {k: v.detach().cpu() for k, v in self.agents[BLACK].net.state_dict().items()}
        jobs = self.ladder.add_snapshot(self.iteration, red, black)
        for j in jobs:
            self.elo_q.put(j)
        if manual:
            self.log_event(f"手动发起 Elo 测试：第 {self.iteration} 轮 vs " + "、".join(f"第 {j['b']} 轮" for j in jobs))
        return jobs

    def anchor_snapshot(self, it, quiet=False):
        """把第 it 轮快照派去和锚点对战。还没有锚点时先从现成快照里挑一组，并安排锚点循环赛。"""
        cfg, board = self.cfg, self.anchor
        if not cfg.get("anchor_every"):
            return []
        jobs = []
        if len(board.anchors) < 3:
            want = [int(x) for x in str(cfg.get("anchors_init", "")).split(",") if x.strip()]
            have = [a for a in want if a < it and os.path.exists(board.elo_path(a))]
            if len(have) < 3:
                return []
            board.init_anchors(have)
            self.log_event(f"锚点化 Elo：选定锚点 {', '.join(map(str, have))}，先下一轮锚点循环赛")
        jobs += board.roundrobin_jobs(cfg["anchor_games"], cfg["elo_sims"])
        if it not in board.anchors and os.path.exists(board.elo_path(it)):
            jobs += board.make_jobs(it, cfg["anchor_games"], cfg["elo_sims"], cfg.get("anchor_active", 6))
        for j in jobs:
            self.elo_q.put(j)
        if jobs and not quiet:
            self.log_event(f"锚点化 Elo：第 {it} 轮和 {len(jobs)} 个锚点对战（每个 {2 * cfg['anchor_games']} 盘）")
        return jobs

    def plateau_source(self):
        if self.cfg.get("plateau_source") == "anchor" and len(self.anchor.anchors) >= 3:
            return "anchor"
        return "ladder"

    def start_workers(self):
        self.write_weights()
        self.write_live_cfg()
        self.ladder.ensure_anchor()
        for _ in range(max(1, self.cfg.get("elo_arenas", 2))):   # 竞技场进程（CPU），多开几个免得测评跟不上训练
            p = self.ctx.Process(target=arena_main, daemon=True,
                                 args=(self.cfg, self.elo_q, self.q, self.stop_ev, self.running))
            p.start()
            self.procs.append(p)
        if self.iteration > 0 and len(self.ladder.available()) <= 1:
            self.elo_snapshot()     # 第一次启用天梯：马上给当前网络定个分
        backlog = self.ladder.backfill(self.cfg["elo_every"])   # 上次退出时还没下的对战（只存在内存队列里）
        for j in backlog:
            self.elo_q.put(j)
        if self.cfg.get("anchor_every"):   # 锚点对战同样只存在内存队列里：补上没测完的最新快照和没测过的快照
            ev = self.anchor.evaluated()
            todo = [k for k in self.ladder.available()
                    if k % self.cfg["anchor_every"] == 0 and k not in ev and k not in self.anchor.anchors
                    and k > max(ev + [0])]
            if ev:
                todo = [ev[-1]] + todo
            n = sum(len(self.anchor_snapshot(k, quiet=True)) for k in todo)
            if n:
                self.log_event(f"补测锚点化 Elo：{n} 场对战（第 {', '.join(map(str, todo))} 轮）")
        if backlog:
            self.log_event(f"补测天梯：{len(set(j['a'] for j in backlog))} 个快照之前没测（重启时任务丢失），"
                           f"补发 {len(backlog)} 场对战")
        infer_qs = [None] * self.cfg["workers"]
        if self.cfg.get("worker_device") == "server":   # 集中 GPU 推理服务（infer.py）
            self.cfg.setdefault("infer_device", self.device.type)   # 和训练用同一种设备（cuda / mps / cpu）
            nw, ns = self.cfg["workers"], max(1, self.cfg.get("infer_servers", 1))
            req_qs = [self.ctx.Queue() for _ in range(ns)]
            resp_qs = [self.ctx.Queue() for _ in range(nw)]
            in_thread = self.cfg.get("infer_thread", True) and self.device.type == "cuda"
            for k in range(ns):   # 开几个服务，让 GPU 同时有几批在算
                n_clients = len(range(k, nw, ns))
                args = (self.cfg, self.weights_path, req_qs[k], resp_qs, self.stop_ev, n_clients)
                if in_thread:   # 主进程里的线程：和训练共用一个 CUDA 上下文，GPU 上不用跨进程轮流
                    import threading
                    threading.Thread(target=server_main, args=args + (True,), daemon=True).start()
                else:
                    p = self.ctx.Process(target=server_main, daemon=True, args=args)
                    p.start()
                    self.procs.append(p)
            infer_qs = [(req_qs[w % ns], resp_qs[w]) for w in range(nw)]
            self.infer_queues = (req_qs, resp_qs)   # 父进程必须持有引用，否则子进程启动前队列就被回收了
        for wid in range(self.cfg["workers"]):
            p = self.ctx.Process(target=worker_main, daemon=True,
                                 args=(wid, self.cfg, self.weights_path, self.q, self.running, self.stop_ev,
                                       infer_qs[wid]))
            p.start()
            self.procs.append(p)

    def shutdown(self):
        self.stop_ev.set()
        self.stop_flag = True
        for p in self.procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()

    # -------------------------------------------------------------- 主循环
    def loop(self):
        if not self.procs:
            self.start_workers()
        while not self.stop_flag:
            try:
                msg = self.q.get(timeout=0.5)
            except queue.Empty:
                self.check_auto_stop()
                self.phase = "自我对弈中" if self.running.is_set() else "已暂停"
                if self.discard_pending and not self.running.is_set():
                    self.log_event(f"训练暂停：作废了 {self.discard_pending} 盘没下完的自我对弈（未进入训练数据）")
                    self.discard_pending = 0
                continue
            try:
                self.handle(msg)
                self.check_auto_stop()   # 每条消息后都检查一下（只是比较时间 / 轮次，开销可以忽略）
                if (self.running.is_set() and self.new_positions >= self.cfg["train_every"]
                        and len(self.replay) >= self.cfg["min_buffer"]):
                    self.train_round()   # 暂停后不再用队列里剩下的对局训练
                    self.check_auto_stop()   # “再训练 N 轮”在训练完一轮时到点
                elif self.running.is_set():
                    self.phase = "自我对弈中"
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.phase = f"出错: {e}"

    def check_plateau(self, it):
        """最新快照的对战全部下完后，看棋力还涨不涨；连续几次不涨就自动暂停。"""
        cfg = self.cfg
        window = cfg.get("plateau_window", 0)
        if not window or not self.running.is_set():
            return
        done = getattr(self, "plateau_done", set())
        self.plateau_done = done
        src = self.plateau_source()
        if src == "anchor":
            if it in done or it != max(self.anchor.evaluated(), default=None) or not self.anchor.complete(it):
                return   # 只看最新的被测快照，且要和锚点全部下完
            done.add(it)
            p = self.anchor.progress(it, window)
        else:
            if it in done or it != max(self.ladder.ratings, default=None):
                return   # 只看最新快照；补测的旧快照不算
            if sum(1 for m in self.ladder.matches if m["a"] == it) < cfg["elo_opponents"]:
                return   # 这个快照的对战还没下完
            done.add(it)
            p = self.ladder.progress(it, window)
        if p is None:
            return
        if p["ref"] < cfg.get("plateau_last_action", 0):
            return   # 刚降过学习率 / 扩过网络：等对照快照也在那之后再判断，免得拿应对之前的棋力比
        flat = p["gain"] < p["err"]
        self.plateau_strikes = getattr(self, "plateau_strikes", 0) + 1 if flat else 0
        self.plateau_last = dict(p, flat=flat, source=src)
        n = cfg["plateau_checks"]
        self.log_event(f"棋力进展（{'锚点化 Elo' if src == 'anchor' else '天梯 Elo'}）：第 {it} 轮比第 {p['ref']} 轮 {p['gain']:+.0f} 分（误差 ±{p['err']:.0f}）"
                       + (f"，不显著（连续 {self.plateau_strikes}/{n} 次）" if flat else "，仍在上涨"))
        if flat and self.plateau_strikes >= n:
            self.plateau_strikes = 0
            self.plateau_step(f"Elo 连续 {n} 次没有显著上涨（窗口 {window} 轮）")

    # -------------------------------------------------------------- 走平时的应对
    def next_stage(self):
        """grow_plan 里比当前网络大的下一档；没有了返回 None。"""
        ch, bl = self.cfg["channels"], self.cfg["blocks"]
        for item in str(self.cfg.get("grow_plan", "")).replace(" ", "").split(","):
            if not item:
                continue
            c, b = (int(x) for x in item.lower().split("x"))
            if c >= ch and b >= bl and (c, b) != (ch, bl) and c % ch == 0:
                return c, b
        return None

    def plateau_step(self, reason, manual=False):
        """依次：降学习率 → 扩网络 → 暂停。返回做了什么。"""
        cfg = self.cfg
        who = "手动推进一档" if manual else reason
        if cfg.get("lr_drops", 0) < cfg.get("lr_drops_max", 1):
            lr = max(cfg["lr"] * cfg.get("lr_decay", 0.3), 1e-5)
            old = cfg["lr"]
            self.update_cfg({"lr": lr})
            cfg["lr_drops"] = cfg.get("lr_drops", 0) + 1
            action = f"学习率 {old:g} → {lr:g}"
        elif self.next_stage():
            c, b = self.next_stage()
            old = f"{cfg['channels']}×{cfg['blocks']}"
            self.grow_network(c, b)
            action = f"网络从 {old} 扩到 {c}×{b}（保持棋力不变），沿用学习率 {cfg['lr']:g} 并预热 {cfg['grow_warmup']} 步"
        else:
            self.log_event(f"{who}：已经降过学习率、网络也扩到了计划的最后一档，自动暂停并存档；"
                           "想接着练就点「开始训练」，或在 grow_plan 里加更大的一档")
            self.set_paused(True)
            self.save()
            return "暂停"
        cfg["plateau_last_action"] = self.iteration
        self.log_event(f"{who}：{action}")
        self.save()
        return action

    def grow_network(self, channels, blocks):
        """把红黑两个网络扩成 channels × blocks（函数不变），换新的优化器，写出新权重让各进程重建网络。"""
        import copy
        from model import grow
        cfg = self.cfg
        with self.train_lock:
            for side in (RED, BLACK):
                ag = self.agents[side]
                src = copy.deepcopy(ag.net).cpu().float()   # 拷贝一份再扩，出错时原网络不受影响
                net = grow(src, channels, blocks).to(self.device)
                ag.net = net.eval()
                ag.opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0),
                                          fused=self.device.type == "cuda")
            cfg["channels"], cfg["blocks"] = channels, blocks
            # 沿用当前学习率（不重置成 lr_base）；新优化器没有动量统计，靠预热过渡
            cfg["lr_drops"], cfg["warmup_left"] = 0, cfg.get("grow_warmup", 0)
            self.write_weights()

    def handle(self, msg):
        kind = msg[0]
        if kind == "plies":
            now = time.time()
            self.speed.append((now, msg[2]))
            while self.speed and now - self.speed[0][0] > 30:
                self.speed.popleft()
        elif kind == "live":
            live = msg[2]
            live.update({"id": "live", "label": "实时对局", "iter": self.iteration, "winner": None,
                         "reason": None, "red": "AI", "black": "AI"})
            self.live = live
        elif kind == "elo" and msg[1].get("kind") == "anchor":
            job, res = msg[1], msg[2]
            self.archive.write("anchor", {"time": time.time(), "a": job["a"], "b": job["b"], "sims": job["sims"],
                                          "games": res["a_red"]["games"] + res["b_red"]["games"]})
            self.anchor.add_result(job, res)
            a, b = job["a"], job["b"]
            sc = (res["a_red"]["red_score"] + res["b_red"]["n"] - res["b_red"]["red_score"]) / \
                 max(1, res["a_red"]["n"] + res["b_red"]["n"])
            self.log_event(f"锚点对战：第 {a} 轮 vs 锚点第 {b} 轮，得分 {sc * 100:.0f}%")
            if a in self.anchor.evaluated() and self.anchor.complete(a):
                r = self.anchor.rat.get(a)
                if r:
                    self.log_event(f"锚点化 Elo：第 {a} 轮 {r[0]:.0f} ± {r[1]:.0f}（以第 {self.anchor.anchors[0]} 轮为 0 分）")
                if self.anchor.maybe_promote(a, self.cfg.get("anchor_promote", 0.75)):
                    self.log_event(f"锚点化 Elo：第 {a} 轮打赢了最强锚点，升为新锚点")
                if self.plateau_source() == "anchor":
                    self.check_plateau(a)
        elif kind == "elo":
            job, res = msg[1], msg[2]
            self.archive.write("elo", {"time": time.time(), "a": job["a"], "b": job["b"], "sims": job["sims"],
                                       "games": res["a_red"]["games"] + res["b_red"]["games"]})
            self.ladder.add_result(job, res)
            r = self.ladder.ratings.get(job["a"])
            if r:
                self.log_event(f"Elo 测试：第 {job['a']} 轮 vs 第 {job['b']} 轮，得分 "
                               f"{self.ladder.matches[-1]['a_score'] * 100:.0f}%；A {r[0]:.0f}，B {r[2]:.0f}")
            if self.plateau_source() == "ladder":
                self.check_plateau(job["a"])
        elif kind == "discard":
            self.discard_pending += msg[2]
            self.discarded_total += msg[2]
            if msg[1] == 0 and self.live:
                self.live = dict(self.live, discarded=True)   # 正在观看的实时对局也作废了
        elif kind == "elo_aborted":
            job = msg[1]
            self.log_event(f"训练暂停：Elo 测试（第 {job['a']} 轮 vs 第 {job['b']} 轮）下到一半，整场作废，恢复后重下")
        elif kind == "elo_error" and msg[1].get("kind") == "anchor":
            self.anchor.drop(msg[1])
            self.log_event(f"锚点对战失败（第 {msg[1]['a']} 轮 vs 第 {msg[1]['b']} 轮）：{msg[2]}")
        elif kind == "elo_error":
            self.ladder.pending = max(0, self.ladder.pending - 1)
            self.log_event(f"Elo 测试失败（第 {msg[1]['a']} 轮 vs 第 {msg[1]['b']} 轮）：{msg[2]}")
        elif kind == "game":
            f = msg[2]
            w = f["winner"]
            pos = f["positions"]
            targets = hindsight_targets([p[1] for p in pos], [p[7] for p in pos], w, self.cfg["td_lambda"])
            for p, z in zip(pos, targets):
                board, side, ply, nocap, moves, pi, action, _ = p
                self.replay.add((board, side, ply, nocap, moves, pi, action, z))
            for r, z in zip(f["moves"], targets):
                r["z"] = round(z, 3)
            self.new_positions += f["plies"]
            self.total_games += 1
            self.total_plies += f["plies"]
            rec = f["moves"]
            caps = sum(1 for r in rec if r.get("cap"))
            self.window.append((w, f["reason"], f["plies"], caps))
            with self.lock:
                self.summaries.append({"iter": self.iteration, "w": w, "r": f["reason"], "p": f["plies"],
                                       "m1": rec[0]["n"] if rec else "", "m2": rec[1]["n"] if len(rec) > 1 else ""})
            sample = {"gid": f["gid"], "label": "selfplay", "iter": self.iteration, "winner": w,
                      "reason": f["reason"], "plies": f["plies"], "moves": rec, "red": "AI", "black": "AI"}
            self._add_sample(sample)
            self.archive.write("selfplay", {
                "gid": f["gid"], "iter": self.iteration, "t": round(time.time(), 1), "w": w, "r": f["reason"],
                "n": f["plies"], "sims": rec[0].get("sims") if rec else None, "mv": compact_moves(f["game_moves"]),
                "v": [r["v"] for r in rec], "nv": [r["nv"] for r in rec], "z": [r["z"] for r in rec]})
            if self.total_games % self.cfg["detail_every"] == 0:
                self.archive.write("detail", sample)

    def plies_per_sec(self):
        if len(self.speed) < 2:
            return None
        span = self.speed[-1][0] - self.speed[0][0]
        return sum(p for _, p in list(self.speed)[1:]) / max(span, 1e-6)

    # -------------------------------------------------------------- 训练
    def _make_batch(self, side, n, source=None):
        """在 CPU 上只准备紧凑数组（局面编码 + 稀疏的策略目标），稠密矩阵到 GPU 上再展开。"""
        cfg = self.cfg
        batch = (source or self.replay).sample(n)
        # 红黑镜像：一部分样本上下翻转、红黑对调（价值目标是走子方视角，不用变）
        flip = np.random.random(len(batch)) < cfg.get("mirror_prob", 0.0)
        boards = np.stack([mirror_board(b[0]) if f else b[0] for b, f in zip(batch, flip)])
        sides = np.array([-b[1] if f else b[1] for b, f in zip(batch, flip)])
        mv_list = [MIRROR_MOVE[np.asarray(b[4], np.int64)] if f else np.asarray(b[4], np.int64)
                   for b, f in zip(batch, flip)]
        acts = np.array([MIRROR_MOVE[b[6]] if f else b[6] for b, f in zip(batch, flip)], np.int64)
        x = encode_batch(boards, sides, np.array([b[2] for b in batch], np.float32),
                         np.array([b[3] for b in batch], np.float32), cfg["max_plies"], cfg["no_capture"])
        own = sides == side
        has_pi = np.array([b[5] is not None for b in batch])
        # 有搜索结果的局面（不管哪一方走的）：按完整着法分布学；对方的局面权重 opp_pi_weight
        # 快速推演的步没有搜索结果：自己的不学策略（推得太浅），对方的只学“它实际走了哪步”
        w = np.where(has_pi, np.where(own, 1.0, cfg.get("opp_pi_weight", 1.0)),
                     np.where(own, 0.0, cfg["opp_weight"])).astype(np.float32)
        counts = np.array([len(m) for m in mv_list])
        rows = np.repeat(np.arange(n), counts)
        moves = np.concatenate(mv_list)
        tv = np.concatenate([b[5] if b[5] is not None else np.zeros(len(b[4]), np.float32)
                             for b in batch]).astype(np.float32)
        opp = np.flatnonzero(~has_pi)          # 没有搜索结果的局面：目标 = 实际走的那步（one-hot）
        opp_act = acts[opp]
        z = np.array([b[7] for b in batch], np.float32)
        return x, own, w, rows, moves, tv, opp, opp_act, z

    def train_agent(self, side, steps, source=None, batch=None):
        cfg, dev = self.cfg, self.device
        agent = self.agents[side]
        agent.net.train()
        stats = collections.defaultdict(list)    # 每步的统计留在 GPU 上，最后一次性取回（避免每步同步）
        nan = torch.tensor(float("nan"), device=dev)
        for _ in range(steps):
            x, own, w, rows, moves, tv, opp, opp_act, z = self._make_batch(side, batch or cfg["batch"], source)
            n = len(z)
            xt = torch.from_numpy(x).to(dev, non_blocking=True)
            rt = torch.from_numpy(rows).to(dev, non_blocking=True)
            mt = torch.from_numpy(moves).to(dev, non_blocking=True)
            lt = torch.zeros((n, N_ACTIONS), dtype=torch.bool, device=dev)
            lt[rt, mt] = True
            tt = torch.zeros((n, N_ACTIONS), device=dev)
            tt[rt, mt] = torch.from_numpy(tv).to(dev, non_blocking=True)
            if len(opp):
                tt[torch.from_numpy(opp).to(dev), torch.from_numpy(opp_act).to(dev)] = 1.0
            wt = torch.from_numpy(w).to(dev, non_blocking=True)
            zt = torch.from_numpy(z).to(dev, non_blocking=True)
            logits, v = agent.net(xt)
            masked = logits.masked_fill(~lt, -1e9)
            logp = F.log_softmax(masked, -1)
            pl = (-(tt * logp).sum(-1) * wt).sum() / wt.sum().clamp(min=1e-6)
            vl = F.mse_loss(v, zt)
            loss = pl + vl
            agent.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.net.parameters(), 2.0)
            agent.opt.step()
            with torch.no_grad():
                ot = torch.from_numpy(own).to(dev) & (wt > 0)   # 统计熵、一致率时只看有策略目标的局面
                ent = -(logp.exp() * logp).sum(-1)
                agree = (masked.argmax(-1) == tt.argmax(-1)).float()
                stats["policy_loss"].append(pl.detach())
                stats["value_loss"].append(vl.detach())
                no = ot.sum()
                stats["entropy"].append(torch.where(no > 0, (ent * ot).sum() / no.clamp(min=1), nan))
                stats["agree"].append(torch.where(no > 0, (agree * ot).sum() / no.clamp(min=1), nan))
                nn_ = (~ot).sum()
                stats["opp_agree"].append(torch.where(nn_ > 0, (agree * ~ot).sum() / nn_.clamp(min=1), nan))
        agent.net.eval()
        out = {}
        for k, vals in stats.items():
            a = torch.stack(vals).float().cpu().numpy()
            a = a[~np.isnan(a)]
            if len(a):
                out[k] = float(a.mean())
        out["samples"] = steps * cfg["batch"]
        return out

    def train_round(self):
        cfg = self.cfg
        t0 = time.time()
        self.phase = "学习更新"
        steps = max(1, min(200, self.new_positions * cfg["replay_ratio"] // cfg["batch"]))
        if cfg.get("warmup_left", 0) > 0:   # 扩网络后的学习率预热：新优化器没有动量统计，一上来就用全学习率容易把网络带偏
            total = max(1, cfg.get("grow_warmup", 1))
            scale = 1.0 - cfg["warmup_left"] / total
            for ag in self.agents.values():
                for g in ag.opt.param_groups:
                    g["lr"] = cfg["lr"] * max(scale, 1.0 / total)
            cfg["warmup_left"] = max(0, cfg["warmup_left"] - steps)
            if cfg["warmup_left"] == 0:
                for ag in self.agents.values():
                    for g in ag.opt.param_groups:
                        g["lr"] = cfg["lr"]
        upd = {}
        with self.train_lock:
            for side, key in ((RED, "red"), (BLACK, "black")):
                if cfg["freeze_" + key]:
                    prev = self.history[-1][key] if self.history else {}
                    upd[key] = dict(prev, frozen=True)
                else:
                    upd[key] = self.train_agent(side, steps)
            self.write_weights()
        self.iteration += 1
        win = self.window or [(0, "超步数", 0, 0)]
        n = len(win)
        entry = {
            "iter": self.iteration, "time": time.time(), "games": self.total_games,
            "red_win": sum(1 for x in win if x[0] == RED) / n,
            "black_win": sum(1 for x in win if x[0] == BLACK) / n,
            "draw": sum(1 for x in win if x[0] == 0) / n,
            "avg_len": float(np.mean([x[2] for x in win])),
            "reasons": dict(collections.Counter(x[1] for x in win)),
            "captures": float(np.mean([x[3] for x in win])),
            "n_games": len(self.window),
            "red": upd["red"], "black": upd["black"],
            "plies_per_sec": self.plies_per_sec(),
            "buffer": len(self.replay), "train_steps": steps,
            "train_sec": time.time() - t0,
        }
        self.window = []
        self.new_positions = 0
        anchor_due = cfg.get("anchor_every") and self.iteration % cfg["anchor_every"] == 0
        if self.iteration % cfg["elo_every"] == 0 or anchor_due:
            self.elo_snapshot()
        if anchor_due:
            self.anchor_snapshot(self.iteration)
        if self.iteration % cfg["eval_every"] == 0:
            self.phase = "测试：网络直觉对随机"
            entry["eval"] = self.evaluate()
        entry["iter_sec"] = time.time() - (self.history[-1]["time"] if self.history else t0)
        with self.lock:
            self.history.append(entry)
        if self.iteration % cfg["save_every"] == 0:
            self.save()
        self.phase = "自我对弈中" if self.running.is_set() else "已暂停"

    def status(self):
        s = super().status()
        s.update({"plies_per_sec": self.plies_per_sec(), "buffer": len(self.replay),
                  "workers": len([p for p in self.procs if p.is_alive()]), "sims": self.cfg["sims"],
                  "new_positions": self.new_positions, "human_games": self.human_games,
                  "live_params": {k: {"value": self.cfg[k], "type": t.__name__, "min": lo, "max": hi, "desc": d}
                                  for k, (t, lo, hi, d) in LIVE_PARAMS.items()},
                  "events": list(self.events)[-12:][::-1],
                  "elo": self.ladder.latest(), "elo_pending": self.ladder.pending,
                  "anchor": self.anchor.state(),
                  "archive_mb": round(self.archive.size_mb(), 1), "discarded_total": self.discarded_total,
                  "snapshots_n": len(self.ladder.available()),
                  "arch": f"{self.cfg['channels']}×{self.cfg['blocks']}", "next_stage": self.next_stage(),
                  "plateau": {"window": self.cfg.get("plateau_window", 0), "checks": self.cfg.get("plateau_checks"),
                              "lr_drops": self.cfg.get("lr_drops", 0), "lr_drops_max": self.cfg.get("lr_drops_max", 1),
                              "last_action": self.cfg.get("plateau_last_action", 0),
                              "source": self.plateau_source(), "anchor_every": self.cfg.get("anchor_every"),
                              "strikes": getattr(self, "plateau_strikes", 0),
                              "last": getattr(self, "plateau_last", None)}})
        return s

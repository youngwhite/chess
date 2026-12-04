"""Elo 天梯：定期把当前网络存成快照，让它和历史快照交叉对战，拟合红黑两个 AI 各自的等级分。

- 选手：每个快照里的红方网络 R_k、黑方网络 B_k 各算一个选手。
- 对局：新快照 k 与若干历史快照 j 交叉对战：R_k 对 B_j、R_j 对 B_k，各下若干盘。
- 基准：第 0 轮（随机初始化的网络）记为 0 分。
- 拟合：最大似然 + 相邻快照的平滑先验，同时估计“红方先手优势”。
  P(红胜) = 1 / (1 + 10^(−(R − B + 先手优势) / 400))，和棋算半胜。
  分差 200 ≈ 高分方期望得分 76%，400 ≈ 91%。
"""
import json
import math
import os
import queue
import random
import time

import numpy as np
import torch

from archive import compact_moves
from mcts import SelfPlay
from model import Net
from xiangqi import BLACK, RED

C = math.log(10) / 400


def make_net(cfg):
    return Net(cfg["channels"], cfg["blocks"], in_planes=17, value_tanh=True)


def save_pair(path, red_sd, black_sd, iteration):
    """只存网络权重（半精度），比完整存档小很多。"""
    ck = {"iter": iteration,
          "red": {k: v.detach().cpu().half() for k, v in red_sd.items()},
          "black": {k: v.detach().cpu().half() for k, v in black_sd.items()}}
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


def load_pair(path, cfg):
    ck = torch.load(path, map_location="cpu")
    nets = {}
    for side, key in ((RED, "red"), (BLACK, "black")):
        net = make_net(cfg)
        net.load_state_dict({k: v.float() for k, v in ck[key].items()})
        nets[side] = net.eval()
    return nets


def play_match(net_red, net_black, n, cfg, run_ev=None, stop_ev=None):
    sp = SelfPlay({RED: net_red, BLACK: net_black}, cfg, n, "elo", refill=False)
    results = []
    while not sp.done():
        if (run_ev is not None and not run_ev.is_set()) or (stop_ev is not None and stop_ev.is_set()):
            return None      # 训练暂停：这场没下完的对战作废
        results += sp.step()
    return results


def summarize(results, red_iter, black_iter):
    w = sum(1 for r in results if r["winner"] == RED)
    l = sum(1 for r in results if r["winner"] == BLACK)
    d = len(results) - w - l
    return {"red_win": w, "draw": d, "black_win": l, "n": len(results),
            "red_score": w + 0.5 * d, "avg_plies": float(np.mean([r["plies"] for r in results])),
            "games": [{"red": red_iter, "black": black_iter, "w": r["winner"], "r": r["reason"], "n": r["plies"],
                       "mv": compact_moves(r["game_moves"]), "v": [m["v"] for m in r["moves"]]} for r in results]}


def arena_main(cfg, job_q, out_q, stop_ev, run_ev=None):
    """竞技场进程：按任务下评测对局。评测时少量随机开局 + 少量噪声，保证每盘不重样。"""
    torch.set_num_threads(1)
    seed = (os.getpid() * 104729 + int(time.time())) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)
    parent = os.getppid()
    while not stop_ev.is_set():
        if os.getppid() != parent:      # 主进程已经不在了：自己退出
            return
        if run_ev is not None and not run_ev.is_set():
            run_ev.wait(0.5)
            continue
        try:
            job = job_q.get(timeout=1.0)
        except queue.Empty:
            continue
        try:
            a = load_pair(job["a_path"], cfg)
            b = load_pair(job["b_path"], cfg)
            ecfg = dict(cfg, sims=job["sims"], temp_plies=8, dir_eps=0.1, fast_prob=0.0)   # 天梯：每步推演轮数固定
            t0 = time.time()
            g1 = play_match(a[RED], b[BLACK], job["games"], ecfg, run_ev, stop_ev)    # 新红 vs 旧黑
            g2 = play_match(b[RED], a[BLACK], job["games"], ecfg, run_ev, stop_ev) if g1 is not None else None   # 旧红 vs 新黑
            if stop_ev.is_set():
                break
            if g1 is None or g2 is None:
                # 暂停时下到一半：整场作废，放回队列，恢复训练后从头重下
                job_q.put(job)
                out_q.put(("elo_aborted", job, None))
                continue
            r1 = summarize(g1, job["a"], job["b"])
            r2 = summarize(g2, job["b"], job["a"])
            out_q.put(("elo", job, {"a_red": r1, "b_red": r2, "seconds": time.time() - t0}))
        except Exception as e:  # 快照被清理等情况：报告后继续
            out_q.put(("elo_error", job, str(e)))


def fit_ratings(records, iters, sigma=300.0, adv_sd=200.0):
    """records: [(红方快照, 黑方快照, 红方得分, 盘数)]。返回 ({iter: (R, R误差, B, B误差)}, 先手优势)。"""
    iters = sorted(iters)
    n = len(iters)
    if n == 0:
        return {}, 0.0
    ir = {k: i for i, k in enumerate(iters)}
    ib = {k: n + i for i, k in enumerate(iters)}
    adv = 2 * n
    P = 2 * n + 1
    theta = np.zeros(P)
    free = np.ones(P, bool)
    free[ir[iters[0]]] = free[ib[iters[0]]] = False     # 基准固定为 0
    H = np.zeros((P, P))
    for _ in range(60):
        g = np.zeros(P)
        H = np.zeros((P, P))
        for r, b, s, cnt in records:
            if r not in ir or b not in ib:
                continue
            idx = (ir[r], ib[b], adv)
            sg = (1.0, -1.0, 1.0)
            d = C * (theta[idx[0]] - theta[idx[1]] + theta[adv])
            p = 1.0 / (1.0 + math.exp(-d))
            gr = C * (s - cnt * p)
            w = C * C * cnt * p * (1 - p)
            for i, si in zip(idx, sg):
                g[i] += si * gr
                for j, sj in zip(idx, sg):
                    H[i, j] -= si * sj * w
        for m in (ir, ib):     # 相邻快照的平滑先验，避免全胜/全负时分数发散
            for k0, k1 in zip(iters, iters[1:]):
                u, v = m[k1], m[k0]
                diff = theta[u] - theta[v]
                g[u] -= diff / sigma ** 2
                g[v] += diff / sigma ** 2
                H[u, u] -= 1 / sigma ** 2
                H[v, v] -= 1 / sigma ** 2
                H[u, v] += 1 / sigma ** 2
                H[v, u] += 1 / sigma ** 2
        g[adv] -= theta[adv] / adv_sd ** 2
        H[adv, adv] -= 1 / adv_sd ** 2
        Hf = H[np.ix_(free, free)]
        step = np.linalg.solve(-Hf, g[free])
        theta[free] += step
        if np.abs(step).max() < 1e-4:
            break
    err = np.zeros(P)
    err[free] = np.sqrt(np.clip(np.diag(np.linalg.inv(-H[np.ix_(free, free)])), 0, None))
    out = {k: (float(theta[ir[k]]), float(err[ir[k]]), float(theta[ib[k]]), float(err[ib[k]])) for k in iters}
    return out, float(theta[adv])


class Ladder:
    def __init__(self, run_dir, cfg):
        self.cfg = cfg
        self.dir = os.path.join(run_dir, "elo")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "elo.json")
        self.snaps = {}      # iter -> 文件是否还在
        self.records = []    # [红方快照, 黑方快照, 红方得分, 盘数]
        self.matches = []    # 每次对战的摘要
        self.pending = 0
        self.ratings, self.adv = {}, 0.0
        if os.path.exists(self.path):
            with open(self.path) as f:
                d = json.load(f)
            self.snaps = {int(k): v for k, v in d["snaps"].items()}
            self.records = d["records"]
            self.matches = d["matches"]
        self.refit()

    def snap_path(self, it):
        return os.path.join(self.dir, f"it_{it:05d}.pt")

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"snaps": self.snaps, "records": self.records, "matches": self.matches}, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def ensure_anchor(self):
        """第 0 轮基准：用固定随机种子初始化的网络，代表“什么都没学”。"""
        if self.snaps.get(0):
            return
        state = torch.get_rng_state()
        torch.manual_seed(12345)
        red, black = make_net(self.cfg), make_net(self.cfg)
        torch.set_rng_state(state)
        save_pair(self.snap_path(0), red.state_dict(), black.state_dict(), 0)
        self.snaps[0] = True
        self.save()

    def available(self):
        return sorted(k for k, v in self.snaps.items() if v and os.path.exists(self.snap_path(k)))

    def add_snapshot(self, it, red_sd, black_sd):
        """保存快照并返回要下的对战任务。"""
        self.ensure_anchor()
        save_pair(self.snap_path(it), red_sd, black_sd, it)
        self.snaps[it] = True
        picks = self._pick_opponents(it)
        self.thin(keep=set(picks) | {it})
        self.save()
        return self._make_jobs(it, picks)

    def unplayed(self):
        """有快照文件、但一局天梯都没下过的轮次（对战任务只在内存队列里，重启会丢）。"""
        played = {r[0] for r in self.records} | {r[1] for r in self.records}
        return [k for k in self.available() if k > 0 and k not in played]

    def backfill(self, every):
        """给没下过的快照补发对战任务；只补轮次是 every 整数倍的，和当前测评间隔对齐。"""
        jobs = []
        for it in self.unplayed():
            if it % every == 0:
                jobs += self._make_jobs(it, self._pick_opponents(it))
        return jobs

    def _make_jobs(self, it, picks):
        jobs = [{"a": it, "b": j, "a_path": self.snap_path(it), "b_path": self.snap_path(j),
                 "games": self.cfg["elo_games"], "sims": self.cfg["elo_sims"], "time": time.time()} for j in picks]
        self.pending += len(jobs)
        return jobs

    def _pick_opponents(self, it):
        have = [k for k in self.available() if k < it]
        picks = []
        if have:
            picks.append(have[-1])
            if len(have) >= 3:
                picks.append(have[-3])
            older = [k for k in have if k not in picks]
            if older:   # 再加一个更早的对手，拉开分差、校准整条曲线
                picks.append(random.choice(older))
        return list(dict.fromkeys(picks))[: self.cfg["elo_opponents"]]

    def thin(self, keep):
        """elo_pool > 0 时，快照文件太多就删掉与前一个间隔最小的。默认 0 = 全部永久保留。"""
        if self.cfg["elo_pool"] <= 0:
            return
        while True:
            have = self.available()
            if len(have) <= self.cfg["elo_pool"]:
                return
            cands = [(have[i] - have[i - 1], have[i]) for i in range(1, len(have) - 1) if have[i] not in keep]
            if not cands:
                return
            _, victim = min(cands)
            try:
                os.remove(self.snap_path(victim))
            except FileNotFoundError:
                pass
            self.snaps[victim] = False

    def add_result(self, job, res):
        a, b = job["a"], job["b"]
        r1, r2 = dict(res["a_red"]), dict(res["b_red"])
        r1.pop("games", None)
        r2.pop("games", None)
        self.records.append([a, b, r1["red_score"], r1["n"]])
        self.records.append([b, a, r2["red_score"], r2["n"]])
        a_score = (r1["red_score"] + (r2["n"] - r2["red_score"])) / (r1["n"] + r2["n"])
        self.matches.append({"a": a, "b": b, "a_red": r1, "b_red": r2, "a_score": a_score,
                             "seconds": res["seconds"], "time": time.time()})
        self.pending = max(0, self.pending - 1)
        self.refit()
        self.save()

    def refit(self):
        iters = set(self.snaps) | {r[0] for r in self.records} | {r[1] for r in self.records}
        played = {r[0] for r in self.records} | {r[1] for r in self.records}
        self.ratings, self.adv = fit_ratings(self.records, [k for k in iters if k in played or k == 0])

    def progress(self, it, window):
        """第 it 轮快照比约 window 轮之前的快照涨了多少（红黑两方等级分取平均）。

        返回 {"latest", "ref", "gain", "err"}；err 是两者误差合成的一个标准误。没有可比的旧快照时返回 None。
        """
        if it not in self.ratings:
            return None
        refs = [k for k in self.ratings if k <= it - window]
        if not refs:
            return None
        ref = max(refs)
        a, b = self.ratings[it], self.ratings[ref]
        gain = (a[0] + a[2]) / 2 - (b[0] + b[2]) / 2
        err = math.sqrt((a[1] ** 2 + a[3] ** 2) / 4 + (b[1] ** 2 + b[3] ** 2) / 4)
        return {"latest": it, "ref": ref, "gain": gain, "err": err}

    def latest(self):
        if len(self.ratings) < 2:
            return None
        k = max(self.ratings)
        r, re, b, be = self.ratings[k]
        return {"iter": k, "red": r, "red_err": re, "black": b, "black_err": be}

    def state(self):
        rows = [{"iter": k, "red": round(v[0], 1), "red_err": round(v[1], 1),
                 "black": round(v[2], 1), "black_err": round(v[3], 1), "file": bool(self.snaps.get(k))}
                for k, v in sorted(self.ratings.items())]
        avail = set(self.available())
        snaps = [{"iter": k, "red": round(self.ratings[k][0]) if k in self.ratings else None,
                  "black": round(self.ratings[k][2]) if k in self.ratings else None} for k in sorted(avail)]
        return {"ratings": rows, "adv": round(self.adv, 1), "pending": self.pending,
                "matches": self.matches[-30:][::-1], "snapshots": snaps}

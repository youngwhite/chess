"""锚点化 Elo：用一组冻结的历史快照当固定对手，给快照定一个可以横向比较的分数。

和天梯（elo.py）的区别：
- 天梯里新快照只和最近几个快照比，分数靠一串相邻比较接力，误差会累积、分差会被放大；
  而且红只和黑下，“红黑整体差距”和“先手优势”混在一起。
- 这里每个被测快照都和同一组锚点各执红、黑下同样多盘。选手是“一对网络”（同一轮的红网 + 黑网），
  先手优势单独估计。锚点之间互相下过循环赛，刻度是固定的。
- 被测快照打赢最强锚点足够多（默认 ≥75%）时，自动升为新锚点，刻度随棋力一起往上延伸。

训练进程（az.py）每 anchor_every 轮把快照派给竞技场和锚点对战，走平判断用这里的分数；
离线工具 tools/anchor_elo.py 用同一份数据文件做批量补测和出报告。
"""
import json
import math
import os
import shutil
import time

import numpy as np

C = math.log(10) / 400


# ------------------------------------------------------------------ 拟合
def fit(records, ref, delta_sd=100.0, adv_sd=200.0, s_sd=3000.0):
    """records: [{red, black, w, d, l, n}]。

    模型：选手 k = 第 k 轮的(红网, 黑网)。棋力 s_k，红黑偏差 δ_k（红网比整体强多少，黑网就弱多少），
    先手优势 adv。P(红方得分) = σ(C·(s_红 + δ_红 − s_黑 + δ_黑 + adv))，和棋算半分。
    以 s_ref = 0 为基准。δ、adv、s 都加了宽的高斯先验，防止全胜/全负时发散。
    注意先手优势和“所有红网普遍比黑网强”分不开，只有二者之和有意义（见 red_net_adv）。
    返回 {k: (s, s_err, δ, δ_err)}, (adv, adv_err), 协方差矩阵, {k: 下标}。
    """
    players = sorted({r["red"] for r in records} | {r["black"] for r in records})
    if ref not in players:
        raise ValueError(f"基准 {ref} 没有对局")
    n = len(players)
    idx = {k: i for i, k in enumerate(players)}
    P = 2 * n + 1
    ADV = 2 * n
    theta = np.zeros(P)
    free = np.ones(P, bool)
    free[idx[ref]] = False
    rows = [(idx[r["red"]], idx[r["black"]], r["w"] + 0.5 * r["d"], r["n"])
            for r in records if r["n"] and r["red"] != r["black"]]
    for _ in range(100):
        g = np.zeros(P)
        H = np.zeros((P, P))
        for i, j, s, cnt in rows:
            vec = ((i, 1.0), (n + i, 1.0), (j, -1.0), (n + j, 1.0), (ADV, 1.0))
            d = C * sum(theta[k] * v for k, v in vec)
            p = 1.0 / (1.0 + math.exp(-d))
            gr = C * (s - cnt * p)
            w = C * C * cnt * p * (1 - p)
            for k1, v1 in vec:
                g[k1] += v1 * gr
                for k2, v2 in vec:
                    H[k1, k2] -= v1 * v2 * w
        for k in range(n):
            g[k] -= theta[k] / s_sd ** 2
            H[k, k] -= 1 / s_sd ** 2
            g[n + k] -= theta[n + k] / delta_sd ** 2
            H[n + k, n + k] -= 1 / delta_sd ** 2
        g[ADV] -= theta[ADV] / adv_sd ** 2
        H[ADV, ADV] -= 1 / adv_sd ** 2
        step = np.linalg.solve(-H[np.ix_(free, free)], g[free])
        theta[free] += step
        if np.abs(step).max() < 1e-5:
            break
    cov = np.zeros((P, P))
    cov[np.ix_(free, free)] = np.linalg.inv(-H[np.ix_(free, free)])
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = {k: (float(theta[idx[k]]), float(err[idx[k]]), float(theta[n + idx[k]]), float(err[n + idx[k]]))
           for k in players}
    return out, (float(theta[ADV]), float(err[ADV])), cov, idx


def red_net_adv(rat, adv, cov):
    """红方净优势 = 先手优势 + 2·平均 δ（可识别的部分），以及它的标准误。"""
    n = len(rat)
    vec = np.zeros(cov.shape[0])
    vec[-1] = 1.0
    vec[n:2 * n] = 2.0 / n
    mean_d = float(np.mean([v[2] for v in rat.values()]))
    return adv + 2 * mean_d, math.sqrt(max(float(vec @ cov @ vec), 0)), mean_d


def expected(rat, adv, red, black):
    s_r, _, d_r, _ = rat[red]
    s_b, _, d_b, _ = rat[black]
    return 1.0 / (1.0 + math.exp(-C * (s_r + d_r - s_b + d_b + adv)))


def cyclic_share(cells):
    """循环赛里“循环克制”（非传递）成分的占比（HodgeRank 的思路）。

    cells: {(i, j): (i 的总得分, 盘数)}。每对的得分率换成 logit 流，用加权最小二乘拟合 s_i − s_j
    （可传递部分），残差就是循环部分。返回 (循环部分能量占比, 残差卡方, 自由度)。
    """
    ks = sorted({i for i, _ in cells} | {j for _, j in cells})
    if len(ks) < 3:
        return None
    ix = {k: t for t, k in enumerate(ks)}
    A, y, w = [], [], []
    for (i, j), (sc, cnt) in cells.items():
        p = (sc + 0.5) / (cnt + 1.0)            # 加半盘平滑，避免全胜时 logit 无穷大
        row = np.zeros(len(ks))
        row[ix[i]], row[ix[j]] = 1, -1
        A.append(row)
        y.append(math.log(p / (1 - p)))
        w.append(cnt * p * (1 - p))            # logit 的方差约为 1/(n p (1−p))
    A, y, w = np.array(A)[:, 1:], np.array(y), np.array(w)
    W = np.sqrt(w)
    s, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    r = y - A @ s
    chi2 = float((w * r * r).sum())
    total = float((w * y * y).sum())
    return (chi2 / total if total > 0 else 0.0), chi2, len(y) - A.shape[1]


# ------------------------------------------------------------------ 数据
class AnchorBoard:
    """<run>/anchor/anchor.json：{"anchors": [...], "records": [...], "done": [[a, b], ...], "settings": {...}}。

    records 每条是一个方向的若干盘：{red, black, w, d, l, n, plies}；done 记已下完的 (被测, 锚点) 对。
    """

    def __init__(self, run_dir, anchors=None):
        self.run = run_dir
        self.dir = os.path.join(run_dir, "anchor")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "anchor.json")
        self.d = {"anchors": [], "records": [], "done": [], "settings": {}}
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.d = json.load(f)
        if "targets" not in self.d:     # 旧格式：被测快照 = 下过对战、但不是锚点的
            self.d["targets"] = sorted({a for a, _ in self.d["done"]} - set(self.d["anchors"]))
        if not self.d["anchors"] and anchors:
            self.init_anchors(anchors)
        self.queued = set()          # 已派出、还没回来的 (被测, 锚点)
        self.rat, self.adv, self.cov, self.idx = {}, (0.0, 0.0), None, {}
        self.refit()

    @property
    def anchors(self):
        return self.d["anchors"]

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.d, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def elo_path(self, it):
        return os.path.join(self.run, "elo", f"it_{it:05d}.pt")

    def snap(self, it):
        own = os.path.join(self.dir, f"it_{it:05d}.pt")
        return own if os.path.exists(own) else self.elo_path(it)

    def freeze(self, it):
        """锚点快照复制一份到 anchor/ 下，不受天梯清理快照的影响。"""
        dst = os.path.join(self.dir, f"it_{it:05d}.pt")
        if not os.path.exists(dst):
            shutil.copy2(self.elo_path(it), dst)

    def done_pairs(self):
        return {tuple(x) for x in self.d["done"]}

    def init_anchors(self, anchors):
        for a in anchors:
            self.freeze(a)
        self.d["anchors"] = sorted(anchors)
        self.save()

    def roundrobin_jobs(self, games, sims):
        """锚点之间还没下过的循环赛（固定刻度用）。"""
        done = self.done_pairs()
        jobs = []
        for i, a in enumerate(self.anchors):
            for b in self.anchors[i + 1:]:
                if (a, b) in done or (b, a) in done or (a, b) in self.queued:
                    continue
                self.queued.add((a, b))
                jobs.append({"kind": "anchor", "a": a, "b": b, "a_path": self.snap(a), "b_path": self.snap(b),
                             "games": games, "sims": sims, "time": time.time()})
        return jobs

    def evaluated(self):
        """当过被测快照的轮次（后来升为锚点的也算）。"""
        return sorted(self.d["targets"])

    # -------------------------------------------------------------- 派活 / 收结果
    def active(self, k=6, exclude=None):
        """新快照要对战的锚点：按分数取最强的 k 个（最弱的那些谁都打得过，下了也没信息量）。"""
        cands = [a for a in self.anchors if a != exclude]
        cands.sort(key=lambda a: self.rat.get(a, (a, 0))[0])
        return cands[-k:]

    def make_jobs(self, it, games, sims, k=6):
        done = self.done_pairs()
        jobs = []
        for a in self.active(k, exclude=it):
            if (it, a) in done or (it, a) in self.queued:
                continue
            self.queued.add((it, a))
            if it not in self.d["targets"] and it not in self.anchors:
                self.d["targets"] = sorted(self.d["targets"] + [it])
            jobs.append({"kind": "anchor", "a": it, "b": a, "a_path": self.elo_path(it), "b_path": self.snap(a),
                         "games": games, "sims": sims, "time": time.time()})
        return jobs

    def pending(self):
        return len(self.queued)

    def complete(self, it):
        return not any(a == it for a, _ in self.queued) and any(a == it for a, _ in self.done_pairs())

    def drop(self, job):
        self.queued.discard((job["a"], job["b"]))

    def add_result(self, job, res):
        """res 是竞技场的结果：a_red = a 执红那几盘的摘要，b_red = b 执红那几盘。"""
        a, b = job["a"], job["b"]
        for red, black, r in ((a, b, res["a_red"]), (b, a, res["b_red"])):
            self.d["records"].append({"red": red, "black": black, "w": r["red_win"], "d": r["draw"],
                                      "l": r["black_win"], "n": r["n"], "plies": r.get("avg_plies")})
        self.d["done"].append([a, b])
        self.queued.discard((a, b))
        self.refit()
        self.save()

    def score_vs(self, it, anchor):
        sc = n = 0
        for r in self.d["records"]:
            if r["red"] == it and r["black"] == anchor:
                sc, n = sc + r["w"] + 0.5 * r["d"], n + r["n"]
            elif r["black"] == it and r["red"] == anchor:
                sc, n = sc + r["l"] + 0.5 * r["d"], n + r["n"]
        return sc / n if n else None

    def maybe_promote(self, it, threshold=0.75):
        """打赢当前最强锚点 ≥ threshold 就升为新锚点，返回 True。"""
        if it in self.anchors or not self.anchors or not self.complete(it):
            return False
        top = max(self.anchors, key=lambda a: self.rat.get(a, (a, 0))[0])
        sc = self.score_vs(it, top)
        if sc is None or sc < threshold:
            return False
        self.freeze(it)
        self.d["anchors"] = sorted(self.anchors + [it])
        self.save()
        return True

    # -------------------------------------------------------------- 分数
    def refit(self):
        if not self.d["records"] or not self.anchors:
            return
        try:
            self.rat, self.adv, self.cov, self.idx = fit(self.d["records"], self.anchors[0])
        except (ValueError, np.linalg.LinAlgError):
            pass

    def gain(self, a, b):
        """a 比 b 高多少分，以及考虑协方差的标准误。"""
        ia, ib = self.idx[a], self.idx[b]
        v = self.cov[ia, ia] + self.cov[ib, ib] - 2 * self.cov[ia, ib]
        return self.rat[a][0] - self.rat[b][0], math.sqrt(max(float(v), 0))

    def progress(self, it, window):
        """第 it 轮比约 window 轮之前测过的快照（被测快照或锚点）涨了多少。没有可比的返回 None。"""
        if it not in self.rat:
            return None
        refs = [k for k in self.rat if k <= it - window]
        if not refs:
            return None
        ref = max(refs)
        g, e = self.gain(it, ref)
        return {"latest": it, "ref": ref, "gain": g, "err": e}

    def state(self):
        rows = [{"iter": k, "elo": round(v[0], 1), "err": round(v[1], 1), "anchor": k in self.anchors}
                for k, v in sorted(self.rat.items())]
        latest = None
        ev = [k for k in self.evaluated() if k in self.rat and self.complete(k)] + \
             [k for k in self.anchors if k in self.rat and k not in self.evaluated()]
        if ev:
            k = max(ev)
            latest = {"iter": k, "elo": round(self.rat[k][0], 1), "err": round(self.rat[k][1], 1)}
        return {"ref": self.anchors[0] if self.anchors else None, "anchors": self.anchors,
                "latest": latest, "pending": self.pending(), "ratings": rows}

"""两个独立的 AI（红方、黑方各一个网络）通过自我对弈 + PPO 强化学习。

每一轮迭代：
1. 并行下 n_envs 盘棋（红网络执红、黑网络执黑），按策略概率采样走子；
2. 奖励 = 终局胜负(+1/-1) + 吃子塑形奖励（吃子得分、被吃扣分，零和）；
3. 各自用自己那一方的轨迹做 PPO 更新；
4. 每隔若干轮，各自与随机走子的对手对局，检验绝对棋力。
"""
import collections
import json
import os
import random
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import Net, encode
from xiangqi import BLACK, N_ACTIONS, PIECE_VALUE, RED, Game, notation

DEFAULT_CFG = dict(
    n_envs=32,             # 每轮并行对局数
    max_plies=300,         # 超过即判和
    no_capture=120,        # 连续多少步无吃子判和（60 回合）
    channels=64,
    blocks=4,
    lr=3e-4,
    gamma=0.99,
    shaping=0.05,          # 吃子奖励系数：吃车 = 9 * 0.05 = 0.45
    ppo_epochs=3,
    minibatch=512,
    clip=0.2,
    vf_coef=0.5,
    ent_coef=0.01,
    eval_every=5,
    eval_games=16,
    save_every=10,
)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Agent:
    def __init__(self, side, name, cfg, device):
        self.side = side
        self.name = name
        self.device = device
        sp = cfg.get("side_plane", False)
        self.net = Net(cfg["channels"], cfg["blocks"], in_planes=17 if sp else 16,
                       value_tanh=cfg.get("value_tanh", False)).to(device)
        # CUDA 上用 fused Adam：非 fused 版本每步对每个参数做一次 GPU 同步，训练慢一倍多
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0),
                                    fused=device.type == "cuda")

    def masked_logp(self, logits, legals):
        mask = torch.full_like(logits, -1e9)
        flat = [k * N_ACTIONS + m for k, legal in enumerate(legals) for m in legal]
        mask.view(-1)[torch.tensor(flat, device=logits.device)] = 0.0
        return F.log_softmax(logits + mask, dim=-1)


class Trainer:
    algo = "ppo"
    DEFAULTS = DEFAULT_CFG
    LIVE_KEYS = ()

    def __init__(self, run_dir="runs/default", device="auto", cfg=None):
        self.cfg = dict(self.DEFAULTS)
        if cfg:
            self.cfg.update(cfg)
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.device = pick_device(device)
        self._arch_from_ckpt()
        self.agents = {RED: Agent(RED, "红方 AI", self.cfg, self.device),
                       BLACK: Agent(BLACK, "黑方 AI", self.cfg, self.device)}
        self.iteration = 0
        self.total_games = 0
        self.total_plies = 0
        self.history = []                                   # 每轮一条指标
        self.summaries = collections.deque(maxlen=3000)     # 每盘棋的简要结果
        self.samples = collections.deque(maxlen=80)         # 带逐步分析的样本对局
        self.game_seq = 0
        self.lock = threading.Lock()
        self.running = threading.Event()
        self.stop_flag = False
        self.phase = "空闲"
        self.live = None
        self.load()

    # ------------------------------------------------------------------ 对局
    def play_batch(self, players, n, collect=False, detail=True, label="selfplay"):
        """players: {RED: Agent|None, BLACK: Agent|None}，None 表示随机走子。"""
        cfg, dev = self.cfg, self.device
        games = [Game(cfg["max_plies"], cfg["no_capture"]) for _ in range(n)]
        steps = [{RED: [], BLACK: []} for _ in range(n)]
        rec = [] if detail else None
        results = [None] * n
        active = list(range(n))
        for ag in players.values():
            if ag is not None:
                ag.net.eval()
        while active:
            side = games[active[0]].side
            player = players[side]
            legals = [games[i].legal_moves() for i in active]
            if player is None:
                acts = [random.choice(lg) for lg in legals]
                obs = lps = vals = None
                logp_all = None
            else:
                obs = np.stack([encode(games[i], cfg.get("side_plane", False)) for i in active])
                with torch.no_grad():
                    logits, v = player.net(torch.from_numpy(obs).to(dev))
                    logp_all = player.masked_logp(logits, legals)
                    a = torch.multinomial(logp_all.exp(), 1).squeeze(1)
                    lp = logp_all.gather(1, a[:, None]).squeeze(1)
                acts, lps, vals = a.tolist(), lp.tolist(), v.tolist()
            for k, i in enumerate(active):
                g, m = games[i], acts[k]
                if collect and player is not None:
                    steps[i][side].append([obs[k], legals[k], m, lps[k], vals[k], 0.0])
                if detail and i == 0:
                    entry = {"m": m, "n": notation(g.board, m), "s": side,
                             "nl": len(legals[k])}
                    if player is not None:
                        probs = logp_all[k].exp()
                        top = torch.topk(probs, min(5, len(legals[k])))
                        entry["v"] = round(vals[k], 3)
                        entry["c"] = [[mm, notation(g.board, mm), round(pp, 4)]
                                      for mm, pp in zip(top.indices.tolist(), top.values.tolist())]
                        entry["p"] = round(float(probs[m]), 4)
                    rec.append(entry)
                cap = g.push(m)
                if cap and collect:
                    r = cfg["shaping"] * PIECE_VALUE[abs(cap)]
                    if steps[i][side]:
                        steps[i][side][-1][5] += r
                    if steps[i][-side]:
                        steps[i][-side][-1][5] -= r
                if detail and i == 0:
                    rec[-1]["cap"] = cap
                    rec[-1]["mat"] = g.material()
                    rec[-1]["chk"] = g.in_check()
                done, winner, reason = g.status()
                if done:
                    results[i] = (winner, reason, g.ply)
                    if collect and winner != 0:
                        for sd in (RED, BLACK):
                            if steps[i][sd]:
                                steps[i][sd][-1][5] += 1.0 if sd == winner else -1.0
            active = [i for i in active if results[i] is None]
        sample = None
        if detail:
            w, reason, plies = results[0]
            sample = {"id": None, "label": label, "iter": self.iteration, "winner": w,
                      "reason": reason, "plies": plies, "moves": rec,
                      "red": "AI" if players[RED] else "随机", "black": "AI" if players[BLACK] else "随机"}
        return games, results, steps, sample

    # ------------------------------------------------------------------ 学习
    def update(self, agent, trajs):
        cfg, dev = self.cfg, self.device
        obs, legals, acts, old_lp, vals, rets = [], [], [], [], [], []
        for traj in trajs:
            g = 0.0
            out = []
            for st in reversed(traj):
                g = st[5] + cfg["gamma"] * g
                out.append(g)
            out.reverse()
            for st, ret in zip(traj, out):
                obs.append(st[0]); legals.append(st[1]); acts.append(st[2])
                old_lp.append(st[3]); vals.append(st[4]); rets.append(ret)
        n = len(acts)
        if n == 0:
            return {}
        obs_t = torch.from_numpy(np.stack(obs)).to(dev)
        acts_t = torch.tensor(acts, device=dev)
        old_t = torch.tensor(old_lp, device=dev)
        ret_t = torch.tensor(rets, device=dev, dtype=torch.float32)
        adv = ret_t - torch.tensor(vals, device=dev)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        agent.net.train()
        stats = collections.defaultdict(list)
        for _ in range(cfg["ppo_epochs"]):
            perm = torch.randperm(n).tolist()
            for s in range(0, n, cfg["minibatch"]):
                idx = perm[s:s + cfg["minibatch"]]
                it = torch.tensor(idx, device=dev)
                logits, v = agent.net(obs_t[it])
                logp_all = agent.masked_logp(logits, [legals[j] for j in idx])
                lp = logp_all.gather(1, acts_t[it][:, None]).squeeze(1)
                ratio = torch.exp(lp - old_t[it])
                a = adv[it]
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * a).mean()
                vl = F.mse_loss(v, ret_t[it])
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pg + cfg["vf_coef"] * vl - cfg["ent_coef"] * ent
                agent.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.net.parameters(), 1.0)
                agent.opt.step()
                stats["policy_loss"].append(pg.item())
                stats["value_loss"].append(vl.item())
                stats["entropy"].append(ent.item())
                stats["kl"].append((old_t[it] - lp).mean().item())
                stats["clipfrac"].append(((ratio - 1).abs() > cfg["clip"]).float().mean().item())
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out["samples"] = n
        out["mean_return"] = float(np.mean(rets))
        return out

    def evaluate(self):
        n = self.cfg["eval_games"]
        res = {}
        for side in (RED, BLACK):
            players = {RED: None, BLACK: None}
            players[side] = self.agents[side]
            _, results, _, sample = self.play_batch(players, n, collect=False, detail=True,
                                                    label="对随机" + ("(红)" if side == RED else "(黑)"))
            wins = sum(1 for w, _, _ in results if w == side)
            draws = sum(1 for w, _, _ in results if w == 0)
            res["red" if side == RED else "black"] = {
                "score": (wins + 0.5 * draws) / n, "win": wins / n, "draw": draws / n,
                "avg_len": float(np.mean([p for _, _, p in results]))}
            self._add_sample(sample)
        return res

    def _add_sample(self, sample):
        with self.lock:
            self.game_seq += 1
            sample["id"] = self.game_seq
            sample["time"] = time.time()
            self.samples.append(sample)

    def step(self):
        cfg = self.cfg
        t0 = time.time()
        self.phase = "自我对弈"
        games, results, steps, sample = self.play_batch(self.agents, cfg["n_envs"], collect=True)
        t_play = time.time() - t0
        self.phase = "学习更新"
        upd = {}
        for side, key in ((RED, "red"), (BLACK, "black")):
            upd[key] = self.update(self.agents[side], [s[side] for s in steps])
        self.iteration += 1
        sample["iter"] = self.iteration
        self._add_sample(sample)
        plies = sum(p for _, _, p in results)
        self.total_games += len(results)
        self.total_plies += plies
        reasons = collections.Counter(r for _, r, _ in results)
        entry = {
            "iter": self.iteration, "time": time.time(), "games": self.total_games,
            "red_win": sum(1 for w, _, _ in results if w == RED) / len(results),
            "black_win": sum(1 for w, _, _ in results if w == BLACK) / len(results),
            "draw": sum(1 for w, _, _ in results if w == 0) / len(results),
            "avg_len": plies / len(results),
            "reasons": dict(reasons),
            "captures": float(np.mean([sum(1 for st in s[RED] + s[BLACK] if st[5] != 0) for s in steps])),
            "red": upd["red"], "black": upd["black"],
            "plies_per_sec": plies / max(t_play, 1e-6),
            "iter_sec": None,
        }
        with self.lock:
            for g, (w, reason, p) in zip(games, results):
                ms = g.moves
                first = notation(Game().board, ms[0]) if ms else ""
                second = ""
                if len(ms) > 1:
                    g0 = Game()
                    g0.push(ms[0])
                    second = notation(g0.board, ms[1])
                self.summaries.append({"iter": self.iteration, "w": w, "r": reason, "p": p,
                                       "m1": first, "m2": second})
        if self.iteration % cfg["eval_every"] == 0:
            self.phase = "对随机测试"
            entry["eval"] = self.evaluate()
        entry["iter_sec"] = time.time() - t0
        with self.lock:
            self.history.append(entry)
        if self.iteration % cfg["save_every"] == 0:
            self.save()

    def loop(self):
        while not self.stop_flag:
            if not self.running.is_set():
                self.phase = "已暂停"
                self.running.wait(0.5)
                continue
            try:
                self.step()
                self.check_auto_stop()
            except Exception as e:  # 训练异常时暂停而不是让线程静默退出
                import traceback
                traceback.print_exc()
                self.phase = f"出错: {e}"
                self.running.clear()

    # ------------------------------------------------------------------ 查询
    def opening_stats(self, last=600):
        with self.lock:
            rows = list(self.summaries)[-last:]
        c1 = collections.Counter(r["m1"] for r in rows if r["m1"])
        c2 = collections.Counter(r["m2"] for r in rows if r["m2"])
        n = max(len(rows), 1)
        return {"n": len(rows),
                "red": [[k, v / n] for k, v in c1.most_common(10)],
                "black": [[k, v / n] for k, v in c2.most_common(10)]}

    # ------------------------------------------------------------------ 暂停 / 继续
    def control_path(self):
        return os.path.join(self.run_dir, "control.json")

    def set_paused(self, paused, plan=None):
        """只由用户的“暂停 / 开始训练”操作（以及到点自动暂停）调用，状态写盘，重启后保持。
        plan：开始训练时的时长计划，{"iter": 目标轮次} 或 {"time": 截止时间戳}，None = 一直训练。"""
        self.auto_stop = None if paused else plan
        if paused:
            self.running.clear()
        else:
            self.running.set()
        tmp = self.control_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"paused": bool(paused), "time": time.time()}, f)
        os.replace(tmp, self.control_path())
        if hasattr(self, "log_event"):
            self.log_event("暂停训练" if paused else "开始训练" + (f"（{plan['desc']}）" if plan else "（一直训练，直到手动暂停）"))

    def check_auto_stop(self):
        """训练时长到了就自动暂停并存档。"""
        plan = getattr(self, "auto_stop", None)
        if not plan or not self.running.is_set():
            return
        if ("iter" in plan and self.iteration >= plan["iter"]) or ("time" in plan and time.time() >= plan["time"]):
            if hasattr(self, "log_event"):
                self.log_event(f"已完成设定的训练时长（{plan['desc']}），自动暂停")
            self.set_paused(True)
            self.save()

    def user_paused(self):
        try:
            with open(self.control_path()) as f:
                return bool(json.load(f).get("paused"))
        except (FileNotFoundError, ValueError):
            return False

    def status(self):
        h = self.history[-1] if self.history else {}
        return {"algo": self.algo, "running": self.running.is_set(), "last_save": getattr(self, "last_save", None),
                "auto_stop": getattr(self, "auto_stop", None), "phase": self.phase, "iteration": self.iteration,
                "games": self.total_games, "plies": self.total_plies, "device": str(self.device),
                "cfg": self.cfg, "plies_per_sec": h.get("plies_per_sec"), "iter_sec": h.get("iter_sec"),
                "params": sum(p.numel() for p in self.agents[RED].net.parameters())}

    # ------------------------------------------------------------------ 存取
    def checkpoint_dict(self):
        ck = {"iteration": self.iteration, "total_games": self.total_games, "total_plies": self.total_plies,
              "cfg": self.cfg, "game_seq": self.game_seq}
        for side, key in ((RED, "red"), (BLACK, "black")):
            ck[key] = {"net": self.agents[side].net.state_dict(), "opt": self.agents[side].opt.state_dict()}
        return ck

    def save(self):
        self.last_save = time.time()
        ck = self.checkpoint_dict()
        tmp = os.path.join(self.run_dir, "ckpt.pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, os.path.join(self.run_dir, "ckpt.pt"))
        with self.lock:
            data = {"history": self.history, "summaries": list(self.summaries), "samples": list(self.samples)}
        tmp = os.path.join(self.run_dir, "log.json.tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, os.path.join(self.run_dir, "log.json"))
        # 每 100 轮额外存一份快照，便于以后回放不同阶段的棋力
        if self.iteration % self.cfg.get("full_ckpt_every", 100) == 0 and self.iteration:
            torch.save(ck, os.path.join(self.run_dir, f"ckpt_{self.iteration:05d}.pt"))

    def _arch_from_ckpt(self):
        """存档里的网络结构优先（渐进式扩网络后，结构可能已和默认配置不同）。"""
        p = os.path.join(self.run_dir, "ckpt.pt")
        if not os.path.exists(p):
            return
        from model import arch_of
        ck = torch.load(p, map_location="cpu")
        ch, bl, _ = arch_of(ck["red"]["net"])
        self.cfg["channels"], self.cfg["blocks"] = ch, bl

    def load(self):
        p = os.path.join(self.run_dir, "ckpt.pt")
        if not os.path.exists(p):
            return
        ck = torch.load(p, map_location=self.device)
        saved = ck.get("cfg", {})
        for k in self.LIVE_KEYS + getattr(self, "STATE_KEYS", ()):   # 网页上调过的参数、训练状态在重启后保留
            if k in saved:
                self.cfg[k] = saved[k]
        self.iteration = ck["iteration"]
        self.total_games = ck["total_games"]
        self.total_plies = ck.get("total_plies", 0)
        self.game_seq = ck.get("game_seq", 0)
        for side, key in ((RED, "red"), (BLACK, "black")):
            self.agents[side].net.load_state_dict(ck[key]["net"])
            if "opt" in ck[key]:
                self.agents[side].opt.load_state_dict(ck[key]["opt"])
            else:   # 精简存档（绿色版）不带优化器状态：新 Adam 没有动量统计，先预热一段
                self.cfg["warmup_left"] = max(self.cfg.get("warmup_left", 0), self.cfg.get("grow_warmup", 0))
        lp = os.path.join(self.run_dir, "log.json")
        if os.path.exists(lp):
            with open(lp) as f:
                data = json.load(f)
            self.history = [h for h in data["history"] if h["iter"] <= self.iteration]
            self.summaries.extend(data["summaries"])
            self.samples.extend(data["samples"])
        print(f"已从 {p} 恢复：第 {self.iteration} 轮，{self.total_games} 盘")

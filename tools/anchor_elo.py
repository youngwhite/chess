"""锚点化 Elo 评测：用一组冻结的历史快照当固定对手，给任意快照定一个可比的分数。

和训练里的天梯（elo.py）有什么不同：
- 天梯里新快照只和最近几个快照比，对手每次不同，分数靠一串相邻比较接力，误差会累积，
  而且红方只和黑方下，"红黑整体差距"和"先手优势"分不开。
- 这里每个被测快照都和同一组锚点各执红、黑下同样多盘，对手固定，分数可以直接横向比较；
  选手是"一对网络"（同一轮的红网 + 黑网），先手优势单独估计。
- 锚点之间也互相下一轮循环赛，用来固定锚点自己的刻度，并检查有没有"甲胜乙、乙胜丙、丙胜甲"的循环克制。

用法（离线运行，不影响训练进程；只用 CPU）：
    python tools/anchor_elo.py run    [--run runs/az] [--anchors 200,500,...] [--every 500] [--games 10] [--procs 8]
    python tools/anchor_elo.py report [--run runs/az]

结果存在 <run>/anchor/anchor.json（可中断、可续跑：已下完的对战不会重下），
报告写到 <run>/anchor/report.md，拟合结果写到 <run>/anchor/ratings.json。
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from anchor import AnchorBoard as Store, cyclic_share, expected, fit, red_net_adv
DEFAULT_ANCHORS = "200,500,1500,3000,5000,7000,9000"


# ------------------------------------------------------------------ 对局
def _init_worker():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)
    seed = (os.getpid() * 104729 + int(time.time() * 1000)) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _play_job(args):
    """一场对战：a 执红对 b 执黑 games 盘，再 b 执红对 a 执黑 games 盘。"""
    a, b, a_path, b_path, games, cfg = args
    from elo import load_pair, play_match
    from xiangqi import BLACK, RED
    t0 = time.time()
    pa, pb = load_pair(a_path), load_pair(b_path)
    out = []
    for (red_it, red_net), (black_it, black_net) in (((a, pa[RED]), (b, pb[BLACK])), ((b, pb[RED]), (a, pa[BLACK]))):
        res = play_match(red_net, black_net, games, cfg)
        w = sum(1 for r in res if r["winner"] == RED)
        l = sum(1 for r in res if r["winner"] == BLACK)
        out.append({"red": red_it, "black": black_it, "w": w, "d": len(res) - w - l, "l": l, "n": len(res),
                    "plies": float(np.mean([r["plies"] for r in res]))})
    return a, b, out, time.time() - t0


def eval_cfg(sims):
    from az import AZ_CFG
    # 和天梯一样：前 8 步按访问比例随机、根节点少量噪声，保证每盘不重样；不用快推
    return dict(AZ_CFG, sims=sims, temp_plies=8, dir_eps=0.1, fast_prob=0.0)


def cmd_run(args):
    st = Store(args.run)
    elo_dir = os.path.join(args.run, "elo")
    have = sorted(int(f[3:8]) for f in os.listdir(elo_dir) if f.startswith("it_") and f.endswith(".pt"))
    anchors = st.d["anchors"] or [int(x) for x in args.anchors.split(",")]
    if args.add_anchor:
        anchors = sorted(set(anchors) | {int(x) for x in args.add_anchor.split(",")})
    for a in anchors:
        dst = os.path.join(st.dir, f"it_{a:05d}.pt")
        if not os.path.exists(dst):
            src = os.path.join(elo_dir, f"it_{a:05d}.pt")
            if not os.path.exists(src):
                sys.exit(f"锚点快照不存在：{src}")
            shutil.copy2(src, dst)
    st.d["anchors"] = sorted(anchors)
    st.d["settings"] = {"games": args.games, "sims": args.sims}
    targets = [k for k in have if k > 0 and k % args.every == 0]
    if have and args.latest:
        targets.append(have[-1])
    if args.targets:
        targets += [int(x) for x in args.targets.split(",")]
    targets = sorted(set(targets) - set(anchors))

    done = {tuple(x) for x in st.d["done"]}
    jobs = []
    for i, a in enumerate(anchors):                      # 锚点循环赛
        for b in anchors[i + 1:]:
            if (a, b) not in done:
                jobs.append((a, b))
    for t in targets:                                    # 被测快照 × 每个锚点
        for a in anchors:
            if (t, a) not in done:
                jobs.append((t, a))
    st.save()
    print(f"锚点 {anchors}；被测 {len(targets)} 个快照；待下 {len(jobs)} 场"
          f"（每场 {2 * args.games} 盘，{args.sims} 次推演/步），{args.procs} 个进程", flush=True)
    if not jobs:
        return
    cfg = eval_cfg(args.sims)
    payload = [(a, b, st.snap(a), st.snap(b), args.games, cfg) for a, b in jobs]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.procs, initializer=_init_worker) as pool:
        for k, (a, b, recs, sec) in enumerate(pool.imap_unordered(_play_job, payload), 1):
            if a not in st.d["anchors"] and a not in st.d["targets"]:
                st.d["targets"] = sorted(st.d["targets"] + [a])
            st.d["records"] += recs
            st.d["done"].append([a, b])
            st.save()
            sa = sum(r["w"] + 0.5 * r["d"] for r in recs if r["red"] == a) + \
                sum(r["l"] + 0.5 * r["d"] for r in recs if r["black"] == a)
            el = time.time() - t0
            print(f"[{k}/{len(jobs)}] 第 {a} 轮 vs 第 {b} 轮：得分 {sa:.1f}/{2 * args.games}，"
                  f"{sec:.0f} 秒；已用 {el / 60:.1f} 分钟，预计还要 {el / k * (len(jobs) - k) / 60:.0f} 分钟", flush=True)
    cmd_report(args)


def cmd_report(args):
    st = Store(args.run)
    recs, anchors = st.d["records"], st.d["anchors"]
    if not recs:
        sys.exit("还没有对局结果")
    ref = anchors[0]
    rat, (adv, adv_err), cov, idx = fit(recs, ref)

    ladder = {}
    lp = os.path.join(args.run, "elo", "elo.json")
    if os.path.exists(lp):
        from elo import fit_ratings
        with open(lp) as f:
            L = json.load(f)
        iters = {r[0] for r in L["records"]} | {r[1] for r in L["records"]} | {0}
        lr, _ = fit_ratings(L["records"], iters)
        if ref in lr:   # 平移到同一个基准，方便对照
            base = (lr[ref][0] + lr[ref][2]) / 2
            ladder = {k: (v[0] + v[2]) / 2 - base for k, v in lr.items()}

    # 每个选手对每个锚点的合并得分（两种执色合起来）
    pair = {}
    for r in recs:
        for me, op, sc in ((r["red"], r["black"], r["w"] + 0.5 * r["d"]), (r["black"], r["red"], r["l"] + 0.5 * r["d"])):
            c = pair.setdefault((me, op), [0.0, 0])
            c[0] += sc
            c[1] += r["n"]

    # 拟合优度：每个 (红, 黑) 格子的标准化残差
    chi2, cells, worst = 0.0, 0, []
    for r in recs:
        p = expected(rat, adv, r["red"], r["black"])
        sc = r["w"] + 0.5 * r["d"]
        var = r["n"] * p * (1 - p)
        if var > 0.25:
            z = (sc - r["n"] * p) / math.sqrt(var)
            chi2 += z * z
            cells += 1
            worst.append((abs(z), z, r["red"], r["black"], sc, r["n"], p))
    worst.sort(reverse=True)
    cyc = cyclic_share({(i, j): tuple(v) for (i, j), v in pair.items() if i in anchors and j in anchors and i < j})

    players = sorted(rat)
    net_adv, net_adv_err, mean_d = red_net_adv(rat, adv, cov)
    rows = []
    for k in players:
        s, se, d, de = rat[k]
        rows.append({"iter": k, "anchor": k in anchors, "elo": round(s, 1), "err": round(se, 1),
                     "red_minus_black": round(2 * (d - mean_d), 1), "rb_err": round(2 * de, 1),
                     "ladder": round(ladder[k], 1) if k in ladder else None,
                     "vs": {str(a): [round(pair[(k, a)][0] / pair[(k, a)][1], 3), pair[(k, a)][1]]
                            for a in anchors if (k, a) in pair}})
    out = {"ref": ref, "anchors": anchors, "red_net_adv": round(net_adv, 1), "red_net_adv_err": round(net_adv_err, 1),
           "chi2": round(chi2, 1), "cells": cells, "cyclic": cyc and round(cyc[0], 4),
           "games": sum(r["n"] for r in recs), "time": time.time(), "players": rows}
    with open(os.path.join(st.dir, "ratings.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 相邻 1000 轮的涨幅（带协方差的标准误）
    def gain(a, b):
        ia, ib = idx[a], idx[b]
        v = cov[ia, ia] + cov[ib, ib] - 2 * cov[ia, ib]
        return rat[a][0] - rat[b][0], math.sqrt(max(v, 0))

    L = []
    L.append(f"# 锚点化 Elo 评测（{os.path.basename(os.path.abspath(args.run))}）\n")
    L.append(f"- 以第 {ref} 轮快照为 0 分；锚点：{', '.join(map(str, anchors))}")
    L.append(f"- 共 {out['games']} 盘；每场每种执色 {st.d['settings'].get('games')} 盘，"
             f"每步 {st.d['settings'].get('sims')} 次推演")
    L.append(f"- 红方净优势（先手优势 + 红网整体比黑网强，二者分不开）：{net_adv:+.0f} ± {net_adv_err:.0f} 分")
    L.append(f"- 拟合优度：卡方 {chi2:.0f} / {cells} 个格子（模型完全成立时约等于格子数减参数数）")
    if cyc:
        L.append(f"- 锚点循环赛里“循环克制”（非传递）成分占 {cyc[0] * 100:.1f}%（卡方 {cyc[1]:.1f}，自由度 {cyc[2]}）")
    L.append("")
    head = "| 轮次 | 锚点化 Elo | ± | 红网−黑网（相对平均） | 天梯 Elo（同基准） | " + " | ".join(f"对 {a}" for a in anchors) + " |"
    L.append(head)
    L.append("|" + "---|" * (5 + len(anchors)))
    for row in rows:
        vs = " | ".join(f"{row['vs'][str(a)][0] * 100:.0f}%" if str(a) in row["vs"] else "" for a in anchors)
        lad = f"{row['ladder']:.0f}" if row["ladder"] is not None else ""
        tag = " ⚓" if row["anchor"] else ""
        L.append(f"| {row['iter']}{tag} | {row['elo']:.0f} | {row['err']:.0f} | {row['red_minus_black']:+.0f} | {lad} | {vs} |")
    L.append("")
    L.append("## 每 1000 轮的涨幅（锚点化）\n")
    L.append("| 区间 | 涨幅 | ± |")
    L.append("|---|---|---|")
    for k in players:
        prev = [p for p in players if p <= k - 1000]
        if prev:
            b = max(prev)
            g, e = gain(k, b)
            L.append(f"| {b} → {k} | {g:+.0f} | {e:.0f} |")
    L.append("")
    L.append("## 偏离模型最大的格子\n")
    L.append("| 红方 | 黑方 | 红方得分 | 模型预期 | z |")
    L.append("|---|---|---|---|---|")
    for _, z, r, b, sc, n, p in worst[:10]:
        L.append(f"| {r} | {b} | {sc:.1f}/{n} | {n * p:.1f} | {z:+.1f} |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(st.dir, "report.md"), "w") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "az"))
    ap.add_argument("--anchors", default=DEFAULT_ANCHORS, help="首次运行时的锚点轮次（之后以 anchor.json 为准）")
    ap.add_argument("--add-anchor", default="", help="追加锚点（模型变强、超出最强锚点时用）")
    ap.add_argument("--every", type=int, default=500, help="评测轮次是它整数倍的快照")
    ap.add_argument("--targets", default="", help="额外评测的轮次，逗号分隔")
    ap.add_argument("--no-latest", dest="latest", action="store_false", help="不评测最新快照")
    ap.add_argument("--games", type=int, default=10, help="每场每种执色下几盘")
    ap.add_argument("--sims", type=int, default=32, help="每步推演次数（和天梯一致）")
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    (cmd_run if args.cmd == "run" else cmd_report)(args)


if __name__ == "__main__":
    main()

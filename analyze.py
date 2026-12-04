"""离线分析工具：读取存档的对局、历史模型和 Elo 记录。

命令行：
    python3 analyze.py summary            # 按训练阶段统计胜负、步数、将死率、开局
    python3 analyze.py elo                # Elo 天梯表
    python3 analyze.py show w3-17         # 打印某盘棋的中文棋谱（按 gid 查找）
    python3 analyze.py export out.csv     # 导出所有自我对弈的摘要为 CSV
    （都可加 --run runs/az 指定实验目录）

在 Python / Jupyter 里：
    from analyze import games, replay, load_snapshot
    for g in games("runs/az"):           # 每盘自我对弈
        ...
    pos = replay(g["mv"])                 # → [(着法中文, Game 局面), ...]
    nets = load_snapshot("runs/az", 200)  # → {1: 红方网络, -1: 黑方网络}
"""
import argparse
import collections
import csv
import os

from archive import from_iccs, read
from xiangqi import Game, notation

RESULT = {1: "红胜", -1: "黑胜", 0: "和"}


def games(run_dir, kind="selfplay"):
    """kind: selfplay / detail / human / elo / events"""
    return read(run_dir, kind)


def replay(mv, max_plies=300, no_capture=120):
    """ICCS 着法串 → [(中文记谱, 走完这步后的 Game 副本), ...]"""
    g = Game(max_plies, no_capture)
    out = []
    for s in mv.split():
        m = from_iccs(s)
        n = notation(g.board, m)
        g.push(m)
        out.append((n, g.copy(keep_moves=True)))
    return out


def load_snapshot(run_dir, iteration, cfg=None):
    from elo import load_pair
    cfg = cfg or {"channels": 64, "blocks": 4}
    return load_pair(os.path.join(run_dir, "elo", f"it_{iteration:05d}.pt"), cfg)


def cmd_summary(run, bucket):
    stats = collections.defaultdict(lambda: collections.Counter())
    opens = collections.defaultdict(collections.Counter)
    for g in games(run):
        b = g["iter"] // bucket * bucket
        s = stats[b]
        s["n"] += 1
        s[g["w"]] += 1
        s["plies"] += g["n"]
        s["mate"] += g["r"] == "将死"
        first = g["mv"].split()[:1]
        if first:
            opens[b][notation(Game().board, from_iccs(first[0]))] += 1
    print(f"{'轮次':>10} {'盘数':>7} {'红胜':>6} {'黑胜':>6} {'和':>6} {'均步':>6} {'将死':>6}  红方常用首着")
    for b in sorted(stats):
        s = stats[b]
        n = s["n"]
        top = "  ".join(f"{k} {v / n:.0%}" for k, v in opens[b].most_common(3))
        print(f"{b:>5}-{b + bucket - 1:<5}{n:>6} {s[1] / n:>6.0%} {s[-1] / n:>6.0%} {s[0] / n:>6.0%} "
              f"{s['plies'] / n:>6.0f} {s['mate'] / n:>6.0%}  {top}")


def cmd_elo(run):
    path = os.path.join(run, "elo", "elo.json")
    from elo import Ladder
    lad = Ladder(run, {"elo_pool": 0, "channels": 64, "blocks": 4})
    st = lad.state()
    print(f"红方先手优势 {st['adv']:+.0f}   （数据：{path}）")
    print(f"{'轮次':>6} {'红方 Elo':>14} {'黑方 Elo':>14}")
    for r in st["ratings"]:
        print(f"{r['iter']:>6} {r['red']:>8.0f} ±{r['red_err']:<4.0f} {r['black']:>8.0f} ±{r['black_err']:<4.0f}")


def cmd_show(run, gid):
    for kind in ("selfplay", "human", "detail"):
        for g in games(run, kind):
            if g.get("gid") == gid:
                mv = g.get("mv") or " ".join(
                    __import__("archive").iccs(m["m"]) for m in g["moves"])
                print(f"{gid}  第 {g['iter']} 轮  {RESULT.get(g.get('w', g.get('winner')), '?')}"
                      f"（{g.get('r', g.get('reason'))}）  {g.get('n', g.get('plies'))} 步")
                rows = replay(mv)
                for i in range(0, len(rows), 2):
                    red = rows[i][0]
                    black = rows[i + 1][0] if i + 1 < len(rows) else ""
                    print(f"{i // 2 + 1:>4}. {red:<8}{black}")
                return
    print("没找到", gid)


def cmd_export(run, out):
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["gid", "iter", "time", "winner", "reason", "plies", "sims", "moves_iccs"])
        n = 0
        for g in games(run):
            w.writerow([g["gid"], g["iter"], g["t"], RESULT[g["w"]], g["r"], g["n"], g.get("sims"), g["mv"]])
            n += 1
    print(f"已导出 {n} 盘到 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["summary", "elo", "show", "export"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--run", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "az"))
    ap.add_argument("--bucket", type=int, default=50, help="summary 按多少轮分组")
    a = ap.parse_args()
    if a.cmd == "summary":
        cmd_summary(a.run, a.bucket)
    elif a.cmd == "elo":
        cmd_elo(a.run)
    elif a.cmd == "show":
        cmd_show(a.run, a.arg)
    else:
        cmd_export(a.run, a.arg or "games.csv")

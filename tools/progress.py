"""终端里的训练进度面板：后台训练时不用开网页，在任何终端（包括 ssh 进来的）都能看。

    python3 tools/progress.py              # 每 5 秒刷新，Ctrl+C 退出
    python3 tools/progress.py --once       # 只打印一次（适合脚本 / 定时任务）
    python3 tools/progress.py -n 10        # 每 10 秒刷新

从自己的电脑上看（不用开隧道）：

    ssh -t <这台机器> "cd <仓库目录> && python3 tools/progress.py"

数据来自本机正在运行的 server.py（127.0.0.1:8000 的 /api/status、/api/metrics、/api/elo）。
服务没在运行时，改为读存档目录里的 log.json，显示最后一次保存的状态。
只用标准库，不需要 torch。
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPARK = "▁▂▃▄▅▆▇█"
USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def color(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else str(text)


def bold(t):
    return color(t, "1")


def dim(t):
    return color(t, "2")


def green(t):
    return color(t, "32")


def yellow(t):
    return color(t, "33")


def red(t):
    return color(t, "31")


def get(url, path, timeout=3.0):
    with urllib.request.urlopen(url + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def sparkline(values, width=48):
    if not values:
        return ""
    if len(values) > width:   # 均匀抽样到 width 个点，保留最后一个
        step = (len(values) - 1) / (width - 1)
        values = [values[round(i * step)] for i in range(width)]
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, int((v - lo) / span * (len(SPARK) - 1) + 0.5))] for v in values)


def window_stats(history, seconds):
    """按完成的对局算实际吞吐（网页上的 plies_per_sec 不是实际速度）。"""
    if len(history) < 2:
        return None
    end = history[-1]["time"]
    sub = [e for e in history if e["time"] >= end - seconds]
    if len(sub) < 2:
        sub = history[-2:]
    t = sub[-1]["time"] - sub[0]["time"]
    if t <= 0:
        return None
    games = sub[-1]["games"] - sub[0]["games"]
    n = sum(e.get("n_games", 0) for e in sub[1:])
    avg_len = sum(e["avg_len"] * e.get("n_games", 0) for e in sub[1:]) / n if n else 0
    return {"plies_per_sec": games * avg_len / t, "iters_per_min": (len(sub) - 1) / t * 60,
            "games_per_min": games / t * 60, "minutes": t / 60}


def mean(rows, f):
    vals = [v for v in (f(r) for r in rows) if v is not None]
    return sum(vals) / len(vals) if vals else None


def fmt(v, spec, none="—"):
    return none if v is None else format(v, spec)


def ago(ts):
    s = max(0, time.time() - ts)
    if s < 60:
        return f"{s:.0f} 秒前"
    if s < 3600:
        return f"{s / 60:.0f} 分钟前"
    return f"{s / 3600:.1f} 小时前"


def collect(url, run_dir):
    """返回面板需要的数据；服务不在时退回读存档文件。"""
    try:
        st = get(url, "/api/status")
        since = max(0, st["iteration"] - 400)
        hist = get(url, f"/api/metrics?since={since}")
        elo = get(url, "/api/elo")
        return {"online": True, "status": st, "history": hist, "elo": elo}
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        pass
    hist = []
    try:
        with open(os.path.join(run_dir, "log.json")) as f:
            hist = json.load(f)["history"][-400:]
    except (OSError, ValueError, KeyError):
        pass
    paused = None
    try:
        with open(os.path.join(run_dir, "control.json")) as f:
            paused = json.load(f).get("paused")
    except (OSError, ValueError):
        pass
    return {"online": False, "status": None, "history": hist, "elo": None, "paused": paused}


def render(d, url, interval):
    out = []
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    tail = f"每 {interval:g} 秒刷新 · Ctrl+C 退出" if interval else ""
    out.append(f"{bold('中国象棋 AlphaZero 训练进度')}   {dim(now)}   {dim(tail)}")
    out.append("")
    st, hist, elo = d["status"], d["history"], d["elo"]

    # ---- 状态
    if not d["online"]:
        last = hist[-1] if hist else None
        where = f"最后存档：第 {last['iter']} 轮（{ago(last['time'])}）" if last else "没有找到训练记录"
        flag = "已手动暂停" if d.get("paused") else "服务未运行"
        out.append(f"状态    {red('■ ' + flag)}   {where}")
        out.append(dim(f"        （{url} 连不上；启动：systemctl --user start chess-az 或 python3 server.py）"))
        out.append("")
    else:
        if st["running"]:
            state = green("● 训练中") + f"（{st['phase']}）"
        elif str(st.get("phase", "")).startswith("出错"):
            state = red("● " + st["phase"])
        else:
            state = yellow("‖ 已暂停")
        plan = st.get("auto_stop")
        plan = f" · 计划：{plan['desc']}" if plan and plan.get("desc") else ""
        out.append(f"状态    {state}   第 {bold(st['iteration'])} 轮 · 累计 {st['games']:,} 盘{plan}")
    if not hist:
        return "\n".join(out)

    # ---- 速度
    w5 = window_stats(hist, 300)
    if w5:
        speed = bold("%.0f" % w5["plies_per_sec"])
        note = dim("（最近 %.0f 分钟，按下完的对局计算）" % w5["minutes"])
        out.append(f"速度    {speed} 步/秒 · {w5['iters_per_min']:.1f} 轮/分钟 · {w5['games_per_min']:.0f} 盘/分钟   {note}")
    last = hist[-1]
    out.append(f"        最后一轮：{ago(last['time'])}，训练 {last.get('train_sec', 0):.1f} 秒 / 整轮 {last.get('iter_sec') or 0:.1f} 秒"
               + (f" · 回放池 {st['buffer']:,} 局面" if st else ""))

    # ---- 训练指标（最近 20 轮平均）
    r20 = hist[-20:]
    g = lambda side, k: mean(r20, lambda e: e.get(side, {}).get(k))
    out.append(f"损失    策略 红 {fmt(g('red', 'policy_loss'), '.3f')} / 黑 {fmt(g('black', 'policy_loss'), '.3f')}   "
               f"价值 红 {fmt(g('red', 'value_loss'), '.4f')} / 黑 {fmt(g('black', 'value_loss'), '.4f')}   "
               f"{dim('（最近 20 轮平均）')}")
    ag_r, ag_b = g("red", "agree"), g("black", "agree")
    out.append(f"        直觉与搜索一致率 红 {fmt(ag_r and ag_r * 100, '.0f')}% / 黑 {fmt(ag_b and ag_b * 100, '.0f')}%   "
               f"策略熵 红 {fmt(g('red', 'entropy'), '.2f')} / 黑 {fmt(g('black', 'entropy'), '.2f')}")

    # ---- 对局结果（最近 50 轮，按盘数加权）
    r50 = hist[-50:]
    n = sum(e.get("n_games", 0) for e in r50)
    if n:
        wr = lambda k: sum(e[k] * e.get("n_games", 0) for e in r50) / n * 100
        L = sum(e["avg_len"] * e.get("n_games", 0) for e in r50) / n
        out.append(f"对局    红胜 {wr('red_win'):.0f}% · 黑胜 {wr('black_win'):.0f}% · 和 {wr('draw'):.0f}% · "
                   f"平均 {L:.0f} 步   {dim(f'（最近 {len(r50)} 轮，{n:,} 盘）')}")
    ev = next((e["eval"] for e in reversed(hist) if "eval" in e), None)
    if ev:
        out.append(f"        对随机走子得分 红 {ev['red']['score'] * 100:.0f}% / 黑 {ev['black']['score'] * 100:.0f}%")

    # ---- Elo
    out.append("")
    rows = (elo or {}).get("ratings") or []
    rows = [r for r in rows if r["iter"] > 0]
    if rows:
        lr = rows[-1]
        best = max(rows, key=lambda r: (r["red"] + r["black"]) / 2)
        avg = [(r["red"] + r["black"]) / 2 for r in rows]
        best_note = dim("历史最高 第 %d 轮（平均 %.0f）" % (best["iter"], (best["red"] + best["black"]) / 2))
        out.append(f"Elo     最新 第 {lr['iter']} 轮：红 {bold(round(lr['red']))} ±{lr['red_err']:.0f} · "
                   f"黑 {bold(round(lr['black']))} ±{lr['black_err']:.0f}   {best_note}")
        out.append(f"        {sparkline(avg)}  " + dim("第 %d–%d 轮，红黑平均" % (rows[0]["iter"], lr["iter"])))
        pend = elo.get("pending", 0)
        if pend:
            out.append(dim(f"        还有 {pend} 场天梯对战待下"))
    elif d["online"]:
        out.append("Elo     还没有测评结果")
    an = (st or {}).get("anchor") or {}
    if an.get("latest"):
        ar = [r for r in an.get("ratings", [])]
        la = an["latest"]
        out.append(f"锚点    第 {la['iter']} 轮：{bold(round(la['elo']))} ±{la['err']:.0f}   "
                   + dim("以第 %s 轮为 0 分 · 锚点 %s" % (an.get("ref"), ",".join(map(str, an.get("anchors", []))))))
        out.append(f"        {sparkline([r['elo'] for r in ar])}  " + dim("第 %d–%d 轮（和固定锚点对战，可横向比较）"
                                                                     % (ar[0]["iter"], ar[-1]["iter"])))
        if an.get("pending"):
            out.append(dim(f"        还有 {an['pending']} 场锚点对战待下"))
    if st:
        pl = st.get("plateau") or {}
        if pl.get("window"):
            lp = pl.get("last")
            src = "锚点化 Elo，每 %s 轮测一次" % pl.get("anchor_every") if pl.get("source") == "anchor" else "天梯 Elo"
            rule = "%s；和 %d 轮前比，连续 %d 次不显著上涨算走平" % (src, pl["window"], pl["checks"])
            if lp:
                verdict = (yellow("不显著（连续 %d/%d 次）" % (pl["strikes"], pl["checks"])) if lp["flat"]
                           else green("仍在上涨"))
                out.append(f"进展    第 {lp['latest']} 轮比第 {lp['ref']} 轮 {lp['gain']:+.0f} 分（±{lp['err']:.0f}），"
                           f"{verdict}   {dim('（' + rule + '）')}")
            else:
                out.append("进展    " + dim("等下一个快照测完再判断（" + rule + "）"))
            # 走平时下一步会做什么
            if pl.get("lr_drops", 0) < pl.get("lr_drops_max", 1):
                nxt = "学习率 × %g" % st["cfg"].get("lr_decay", 0.3)
            elif st.get("next_stage"):
                nxt = "网络扩到 %d×%d" % tuple(st["next_stage"])
            else:
                nxt = "暂停并存档（网络已是计划的最后一档）"
            since = pl.get("last_action") or 0
            wait = (" · 上次应对在第 %d 轮，第 %d 轮之后的快照才开始判断" % (since, since + pl["window"])
                    if since and st["iteration"] < since + pl["window"] + 100 else "")
            out.append(f"        走平时下一步：{bold(nxt)}" + dim(wait))
        else:
            out.append(f"进展    {dim('Elo 走平检测：已关闭（不降学习率、不扩网络、不暂停）')}")

        # ---- 参数与事件
        c = st["cfg"]
        warm = f"（扩网络后预热中，还剩 {c['warmup_left']} 步）" if c.get("warmup_left") else ""
        out.append(f"网络    {bold(st.get('arch', '?'))} · {st['params'] / 1e6:.2f}M 参数 × 2 · 学习率 {c['lr']:g}{warm}")
        out.append(f"参数    replay_ratio {c['replay_ratio']} · 推演 {c['sims']}（快推 {c.get('fast_sims')}，比例 {c.get('fast_prob')}）· "
                   f"λ {c.get('td_lambda')} · Elo 每 {c.get('elo_every')} 轮 · 锚点每 {c.get('anchor_every')} 轮")
        out.append("")
        out.append("最近事件")
        for e in (st.get("events") or [])[:6]:
            t = time.strftime("%H:%M", time.localtime(e["time"]))
            out.append(f"  {dim(t)}  {e['text'][:110]}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="终端里的训练进度面板")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="server.py 的地址（只能是本机，访客没有权限）")
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "az"), help="服务没在运行时读取的存档目录")
    ap.add_argument("-n", "--interval", type=float, default=5.0, help="刷新间隔（秒）")
    ap.add_argument("--once", action="store_true", help="只打印一次")
    args = ap.parse_args()
    if args.once or not sys.stdout.isatty():
        print(render(collect(args.url, args.run), args.url, 0))
        return
    try:
        sys.stdout.write("\033[?25l")   # 隐藏光标
        while True:
            text = render(collect(args.url, args.run), args.url, args.interval)
            sys.stdout.write("\033[H\033[2J" + text + "\n")
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\n")


if __name__ == "__main__":
    main()

"""启动训练线程 + 本地网页观战服务（只用标准库，无需额外安装）。

用法：
    python3 server.py                     # 默认 MCTS (AlphaZero 式)，http://127.0.0.1:8000
    python3 server.py --autostart         # 启动即开始训练
    python3 server.py --sims 128 --workers 12
    python3 server.py --algo ppo          # 旧的纯策略梯度模式（无搜索），存档在 runs/default
    python3 server.py --host 127.0.0.1    # 只允许本机访问（关掉联机）

联机对局：默认监听局域网（0.0.0.0），同一 Wi-Fi 的朋友打开邀请链接就能加入。
从别的电脑来的请求一律当作“访客”：只能用联机对局接口和页面本身需要的文件，
训练控制、存档、上传、本机采样等接口全部拒绝（见 Handler.guest_allowed）。
"""
import argparse
import ipaddress
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from az import AZTrainer
from online import Lobby
from play import PlaySession
from trainer import Trainer

ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(ROOT, "static")

# ------------------------------------------------------------------ 自定义配音 / 音效
# 每个“槽位”最多一个文件，存在 custom_sfx/ 下；上传新的会替换旧的
SFX_DIR = os.path.join(ROOT, "custom_sfx")
SFX_SLOTS = {"move": "落子", "capture": "吃子", "check_sfx": "将军音效", "check_voice": "将军语音",
             "mate_sfx": "绝杀音效", "mate_voice": "绝杀语音", "stale_voice": "困毙语音"}
SFX_EXT = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav",
           "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/aac": ".aac",
           "audio/flac": ".flac", "audio/x-flac": ".flac"}
SFX_MAX = 8 * 1024 * 1024
SFX_TYPES = {".webm": "audio/webm", ".ogg": "audio/ogg", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
             ".aac": "audio/aac", ".flac": "audio/flac"}


def sfx_meta():
    p = os.path.join(SFX_DIR, "meta.json")
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {}


def sfx_save_meta(meta):
    os.makedirs(SFX_DIR, exist_ok=True)
    tmp = os.path.join(SFX_DIR, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(SFX_DIR, "meta.json"))


def sfx_list():
    meta = sfx_meta()
    return {slot: dict(m, url=f"/custom_sfx/{m['file']}?v={int(m['time'])}")
            for slot, m in meta.items() if os.path.exists(os.path.join(SFX_DIR, m["file"]))}


def sfx_delete(slot):
    meta = sfx_meta()
    m = meta.pop(slot, None)
    if m:
        try:
            os.remove(os.path.join(SFX_DIR, m["file"]))
        except FileNotFoundError:
            pass
        sfx_save_meta(meta)
trainer = None
session = None
lobby = None
PORT = 8000


def lan_ips():
    """本机所有可用的 IPv4 地址和说明（用来拼邀请链接），局域网地址排最前。
    默认路由可能走 VPN，所以不能只看默认路由，要把每块网卡都列出来。"""
    found = []
    for cmd in (["ifconfig"], ["ip", "-4", "-o", "addr"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout
            found += re.findall(r"inet (?:addr:)?(\d+\.\d+\.\d+\.\d+)", out)
        except (OSError, subprocess.SubprocessError):
            pass
        if found:
            break
    try:   # 兜底：默认路由对应的地址（UDP connect 不会真的发包）
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sk.connect(("10.255.255.255", 1))
        found.append(sk.getsockname()[0])
        sk.close()
    except OSError:
        pass
    cgnat = ipaddress.ip_network("100.64.0.0/10")
    out = []
    for ip in dict.fromkeys(found):
        a = ipaddress.ip_address(ip)
        if a.is_loopback or a.is_link_local:
            continue
        if a in cgnat:
            out.append((1, ip, "VPN 地址（如 Tailscale，朋友也要连在同一个 VPN 里）"))
        elif a.is_private:
            out.append((0, ip, "局域网地址（朋友连同一个 Wi-Fi 就能打开）"))
        else:
            out.append((2, ip, "公网地址（需要路由器开放端口）"))
    return [(ip, label) for _, ip, label in sorted(out)]


def tunnel_url():
    """tools/tunnel.py 开着隧道时写下的外网地址；隧道进程已经退出就当没有。"""
    try:
        with open(os.path.join(ROOT, ".tunnel_url")) as f:
            info = json.load(f)
        os.kill(int(info["pid"]), 0)
        return info["url"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


# 访客（非本机）可以访问的东西：页面和静态资源、联机对局接口、自定义音效（只读）
GUEST_GET_API = ("/api/whoami", "/api/sfx")
GUEST_POST = ("/api/room/join", "/api/room/wait", "/api/room/act")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=STATIC, **kw)

    def log_message(self, *a):
        pass

    def end_headers(self):
        # 页面和脚本都不缓存：改了前端代码后刷新一下就能用上最新版本
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache, must-revalidate")
        super().end_headers()

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------ 访问控制
    def is_local(self):
        """只有“本机直接访问 127.0.0.1 / localhost”才算本机。经过代理 / 隧道转发来的请求一律算访客。"""
        try:
            if not ipaddress.ip_address(self.client_address[0].split("%")[0]).is_loopback:
                return False
        except ValueError:
            return False
        if any(self.headers.get(h) for h in ("X-Forwarded-For", "Forwarded", "Cf-Connecting-Ip", "X-Real-Ip")):
            return False
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1", "")

    def guest_allowed(self, method, path):
        if method == "POST":
            return path in GUEST_POST
        if path.startswith("/api/"):
            return path in GUEST_GET_API
        return not path.startswith("/local_samples/")    # GarageBand 采样只给本机用

    def deny(self):
        return self.send_json({"error": "这个功能只能在主机上使用", "guest": True}, 403)

    def do_HEAD(self):
        if not self.is_local() and not self.guest_allowed("GET", urlparse(self.path).path):
            return self.deny()
        return super().do_HEAD()

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        t = trainer
        local = self.is_local()
        if not local and not self.guest_allowed("GET", u.path):
            return self.deny()
        if u.path == "/api/whoami":
            links = []
            if local:
                pub = tunnel_url()
                if pub:
                    links.append({"url": pub, "label": "外网地址（朋友在哪都能打开；关掉隧道就失效）"})
                links += [{"url": f"http://{ip}:{PORT}", "label": lb} for ip, lb in lan_ips()]
            return self.send_json({"local": local, "online": lobby is not None, "lan": links})
        if u.path == "/api/sfx":
            return self.send_json(sfx_list())
        if u.path.startswith("/local_samples/"):   # 本机 GarageBand 采样（tools/build_samples.py 生成）
            name = os.path.basename(u.path)
            p = os.path.join(ROOT, "local_samples", name)
            if not (name.endswith(".wav") or name == "manifest.json") or not os.path.isfile(p):
                return self.send_json({"error": "not found"}, 404)
            with open(p, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if name.endswith(".json") else "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if u.path.startswith("/custom_sfx/"):
            name = os.path.basename(u.path)
            p = os.path.join(SFX_DIR, name)
            ext = os.path.splitext(name)[1].lower()
            if name == "meta.json" or ext not in SFX_TYPES or not os.path.isfile(p):
                return self.send_json({"error": "not found"}, 404)
            with open(p, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", SFX_TYPES[ext])
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if u.path == "/api/status":
            return self.send_json(t.status())
        if u.path == "/api/metrics":
            since = int(q.get("since", ["0"])[0])
            with t.lock:
                rows = [h for h in t.history if h["iter"] > since]
            return self.send_json(rows)
        if u.path == "/api/games":
            with t.lock:
                rows = [{k: s.get(k) for k in ("id", "gid", "label", "iter", "winner", "reason", "plies", "red", "black")}
                        for s in t.samples]
            return self.send_json(rows[::-1])
        if u.path in ("/api/live", "/api/game/live"):
            return self.send_json(t.live)
        if u.path.startswith("/api/game/"):
            gid = int(u.path.rsplit("/", 1)[1])
            with t.lock:
                g = next((s for s in t.samples if s["id"] == gid), None)
            return self.send_json(g or {"error": "not found"}, 200 if g else 404)
        if u.path == "/api/play/progress":
            return self.send_json(session.progress_state() if session else {"active": False})
        if u.path == "/api/play":
            return self.send_json(session.state() if session else {"active": False, "unsupported": True})
        if u.path == "/api/elo":
            return self.send_json(trainer.ladder.state() if hasattr(trainer, "ladder") else None)
        if u.path == "/api/snapshots":
            return self.send_json(trainer.snapshots() if hasattr(trainer, "snapshots") else [])
        if u.path == "/api/opening":
            return self.send_json(t.opening_stats())
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        if not self.is_local() and not self.guest_allowed("POST", u.path):
            return self.deny()
        if u.path.startswith("/api/room/"):
            if n > 4096:
                return self.send_json({"error": "请求太大"}, 400)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self.send_json({"error": "格式不对"}, 400)
            return self.send_json(self.room_post(u.path, body))
        if u.path == "/api/sfx/upload":   # 原始音频字节，不是 JSON
            q = parse_qs(u.query)
            slot = q.get("slot", [""])[0]
            if slot not in SFX_SLOTS:
                return self.send_json({"error": "未知的音效位置"}, 400)
            if n <= 0 or n > SFX_MAX:
                return self.send_json({"error": "文件为空或超过 8 MB"}, 400)
            data = self.rfile.read(n)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            orig = q.get("name", ["录音"])[0][:80]
            ext = SFX_EXT.get(ctype) or os.path.splitext(orig)[1].lower()
            if ext not in SFX_TYPES:
                return self.send_json({"error": f"不支持的音频格式（{ctype or orig}）"}, 400)
            sfx_delete(slot)
            os.makedirs(SFX_DIR, exist_ok=True)
            fname = f"{slot}{ext}"
            with open(os.path.join(SFX_DIR, fname), "wb") as f:
                f.write(data)
            meta = sfx_meta()
            meta[slot] = {"file": fname, "name": orig, "size": len(data), "time": time.time(), "label": SFX_SLOTS[slot]}
            sfx_save_meta(meta)
            return self.send_json({"ok": True, "sfx": sfx_list()})
        body = json.loads(self.rfile.read(n) or b"{}")
        if u.path == "/api/sfx/delete":
            sfx_delete(body.get("slot", ""))
            return self.send_json({"ok": True, "sfx": sfx_list()})
        if u.path.startswith("/api/play/") or u.path in ("/api/config", "/api/snapshot", "/api/restore", "/api/elo/run",
                                                       "/api/plateau/step"):
            if session is None:
                return self.send_json({"error": "只有 MCTS 模式支持这个功能"}, 400)
            try:
                return self.send_json(self.mcts_post(u.path, body))
            except Exception as e:
                import traceback
                traceback.print_exc()
                return self.send_json({"error": str(e)}, 500)
        if u.path == "/api/control":
            act = body.get("action")
            if act == "start":
                # 训练时长：forever（一直训练）/ iters（再训练 N 轮）/ minutes（训练 N 分钟）
                mode, n = body.get("duration", "forever"), body.get("amount")
                plan = None
                if mode == "iters" and n:
                    n = max(1, int(n))
                    plan = {"iter": trainer.iteration + n, "desc": f"再训练 {n} 轮，到第 {trainer.iteration + n} 轮暂停"}
                elif mode == "minutes" and n:
                    n = max(1, int(float(n)))
                    plan = {"time": time.time() + n * 60, "desc": f"训练 {n} 分钟"}
                trainer.set_paused(False, plan)
            elif act == "pause":
                trainer.set_paused(True)
                threading.Thread(target=trainer.save, daemon=True).start()
            elif act == "save":
                trainer.save()
            return self.send_json(trainer.status())
        self.send_json({"error": "unknown"}, 404)


    def room_post(self, path, body):
        name = str(body.get("name") or "").strip()[:12]
        rid, token = str(body.get("room") or ""), str(body.get("token") or "")
        if path == "/api/room/create":
            tok, stt = lobby.create(int(body.get("side", 0) or 0), name or "房主")
            return dict(stt, token=tok)
        if path == "/api/room/join":
            tok, stt = lobby.join(rid, name or "朋友", token or None)
            return dict(stt, token=tok) if tok else stt
        if path == "/api/room/wait":
            return lobby.wait(rid, token, int(body.get("since", -1)))
        if path == "/api/room/act":
            return lobby.act(rid, token, str(body.get("action", "")), body)
        return {"error": "unknown"}

    def mcts_post(self, path, body):
        if path == "/api/play/new":
            snap = body.get("snapshot")
            return session.new(int(body.get("side", 1)), int(body.get("sims", 200)), bool(body.get("train", True)),
                               None if snap in (None, "", "current") else int(snap))
        if path == "/api/play/move":
            return session.human_move(int(body["move"]))
        if path == "/api/play/undo":
            return session.undo()
        if path == "/api/play/resign":
            return session.resign()
        if path == "/api/play/draw":
            return session.offer_draw()
        if path == "/api/play/sims":
            return session.set_sims(int(body["sims"]))
        if path == "/api/plateau/step":   # 手动推进一档：降学习率 → 扩网络 → 暂停（和 Elo 走平时自动做的一样）
            return {"action": trainer.plateau_step("", manual=True), "status": trainer.status()}
        if path == "/api/config":
            return {"applied": trainer.update_cfg(body), "status": trainer.status()}
        if path == "/api/elo/run":
            return {"jobs": len(trainer.elo_snapshot(manual=True))}
        if path == "/api/snapshot":
            return {"name": trainer.snapshot()}
        if path == "/api/restore":
            trainer.restore(body["name"], tuple(body.get("sides", ["red", "black"])))
            return {"ok": True}
        return {"error": "unknown"}


def main():
    global trainer, session, lobby, PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0", help="监听地址；0.0.0.0 = 局域网里的朋友也能连（联机对局），127.0.0.1 = 只允许本机")
    ap.add_argument("--algo", choices=["mcts", "ppo"], default="mcts")
    ap.add_argument("--run", default=None, help="存档目录，默认 runs/az（mcts）或 runs/default（ppo）")
    ap.add_argument("--sims", type=int, default=None, help="MCTS 每步模拟次数")
    ap.add_argument("--workers", type=int, default=None, help="MCTS 自我对弈进程数")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--worker-device", default=None, help="自我对弈的推理方式：cpu（默认）、cuda（每个进程各用 GPU）或 server（集中 GPU 推理服务）")
    ap.add_argument("--infer-servers", type=int, default=None, help="--worker-device server 时开几个推理服务进程（默认 1）")
    ap.add_argument("--infer-process", action="store_true", help="推理服务用独立进程（默认是主进程里的线程，和训练共用 CUDA 上下文）")
    ap.add_argument("--slots", type=int, default=None, help="每个自我对弈进程同时下几盘（GPU 推理时调大，例如 64）")
    ap.add_argument("--n-envs", type=int, default=64, help="PPO 每轮并行对局数")
    ap.add_argument("--shaping", type=float, default=None, help="吃子奖励系数，0 表示只看胜负")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--autostart", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    cfg = {"n_envs": args.n_envs}
    for k in ("sims", "workers"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.worker_device is not None:
        cfg["worker_device"] = args.worker_device
    if args.infer_servers is not None:
        cfg["infer_servers"] = args.infer_servers
    if args.infer_process:
        cfg["infer_thread"] = False
    if args.slots is not None:
        cfg["slots_per_worker"] = args.slots
    if args.shaping is not None:
        cfg["shaping"] = args.shaping
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.algo == "mcts":
        args.run = args.run or os.path.join(ROOT, "runs", "az")
        trainer = AZTrainer(run_dir=args.run, device=args.device, cfg=cfg)
        session = PlaySession(trainer)
    else:
        args.run = args.run or os.path.join(ROOT, "runs", "default")
        trainer = Trainer(run_dir=args.run, device=args.device, cfg=cfg)
    PORT = args.port
    lobby = Lobby(trainer.cfg, getattr(trainer, "archive", None))
    threading.Thread(target=trainer.loop, daemon=True).start()
    if trainer.user_paused():
        print("上次是你手动暂停的：保持暂停，在网页上点「开始训练」继续")
    elif args.autostart:
        trainer.running.set()
    def _graceful(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _graceful)
    signal.signal(signal.SIGINT, _graceful)     # 后台启动的进程默认忽略 Ctrl+C，这里恢复
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True      # 联机的长轮询请求不阻塞退出
    url = f"http://127.0.0.1:{args.port}"
    print(f"观战页面: {url}   模式: {args.algo}   设备: {trainer.device}   存档目录: {args.run}")
    if args.host != "127.0.0.1":
        for ip, label in lan_ips():
            print(f"联机：http://{ip}:{args.port}  {label}（访客只能联机对局）")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("保存中…")
        trainer.running.clear()
        trainer.save()
        trainer.stop_flag = True
        if hasattr(trainer, "shutdown"):
            trainer.shutdown()


if __name__ == "__main__":
    main()

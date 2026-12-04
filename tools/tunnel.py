"""开一条 Cloudflare 临时隧道，让不在同一个网络的朋友也能打开联机对局的邀请链接。

    python3 tools/tunnel.py            # 默认转发本机 8000 端口
    python3 tools/tunnel.py --port 8001

- 需要先安装 cloudflared（macOS：brew install cloudflared）；不需要 Cloudflare 账号。
- 隧道开着时，外网地址写在项目根目录的 .tunnel_url 里，网页「邀请朋友」面板会把外网链接排在第一个。
- Ctrl+C 关掉隧道，外网链接立刻失效，.tunnel_url 也会删掉。每次开隧道地址都不一样。
- 从隧道进来的请求一律算“访客”：只能联机对局，训练控制、存档等接口都会被拒绝（见 server.py）。
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL_FILE = os.path.join(ROOT, ".tunnel_url")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    exe = shutil.which("cloudflared") or "/opt/homebrew/bin/cloudflared"
    if not os.path.exists(exe):
        sys.exit("没找到 cloudflared，先运行：brew install cloudflared")
    proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{args.port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def cleanup(*_):
        try:
            os.remove(URL_FILE)
        except FileNotFoundError:
            pass
        if proc.poll() is None:
            proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    url = None
    for line in proc.stdout:
        if url is None:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                url = m.group(0)
                with open(URL_FILE, "w") as f:
                    json.dump({"url": url, "pid": os.getpid(), "time": time.time()}, f)
                print(f"外网地址：{url}", flush=True)
                print("网页「邀请朋友」面板里会出现外网链接；按 Ctrl+C 关掉隧道。", flush=True)
        if "ERR" in line or "error" in line.lower():
            print(line.rstrip(), flush=True)
    cleanup()


if __name__ == "__main__":
    main()

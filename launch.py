"""一键启动：按这台电脑的硬件自动选设备和并行方式，再启动 server.py（绿色版的入口）。

    python launch.py              # 只允许本机访问
    python launch.py --lan        # 同时允许局域网里的朋友联机对局
    python launch.py --autostart  # 启动就开始训练（默认等你在网页上点「开始训练」）

其它参数原样传给 server.py（例如 --port 8100 --workers 6）。
环境变量 CHESS_DEVICE=cpu|cuda|mps 可以强制指定设备；CUDA_MEM_FRAC 限制显存比例。
"""
import os
import runpy
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def free_port(start):
    for port in range(start, start + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def main():
    # 自我对弈进程各自只用 1 个线程，免得几十个进程抢 CPU；必须在 import torch 之前设
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "1")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    import torch

    args = sys.argv[1:]
    lan = "--lan" in args
    args = [a for a in args if a != "--lan"]
    given = {a.split("=")[0] for a in args if a.startswith("--")}
    ncpu = os.cpu_count() or 4
    want = os.environ.get("CHESS_DEVICE", "").lower()

    if want in ("", "cuda") and torch.cuda.is_available():
        dev, name = "cuda", torch.cuda.get_device_name(0)
        # GB10 这类 CPU/GPU 共用内存的机器：不限显存会把整机内存吃光
        frac = os.environ.get("CUDA_MEM_FRAC") or ("0.1" if "GB10" in name else "")
        if frac:
            torch.cuda.set_per_process_memory_fraction(float(frac))
        opts = {"--device": "cuda", "--worker-device": "server", "--slots": "64", "--workers": str(max(2, ncpu - 2))}
    elif want in ("", "mps") and torch.backends.mps.is_available():
        dev, name = "mps", "Apple 芯片 GPU"
        opts = {"--device": "mps", "--worker-device": "server", "--slots": "64", "--workers": str(max(2, ncpu - 2))}
    else:
        dev, name = "cpu", f"{ncpu} 核 CPU"
        # 主进程训练用几个线程；其余核给自我对弈进程（每个进程在自己的 CPU 上跑网络）
        torch.set_num_threads(max(1, min(8, ncpu // 4)))
        opts = {"--device": "cpu", "--worker-device": "cpu", "--slots": "16", "--workers": str(max(1, ncpu - 2))}
    opts["--run"] = os.path.join(HERE, "runs", "az")
    opts["--host"] = "0.0.0.0" if lan else "127.0.0.1"
    opts["--port"] = str(free_port(8000))
    argv = [os.path.join(HERE, "server.py")]
    for k, v in opts.items():
        if k not in given:
            argv += [k, v]
    argv += args
    print(f"设备：{dev}（{name}）  参数：{' '.join(argv[1:])}", flush=True)
    sys.path.insert(0, HERE)
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")


if __name__ == "__main__":
    main()

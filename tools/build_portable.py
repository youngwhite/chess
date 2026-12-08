"""打绿色版：独立的便携 Python + PyTorch/NumPy + 项目代码 + 当前训练好的网络，解压双击就能跑，不用安装。

    python tools/build_portable.py --run runs/az_regrow                 # 打全部平台
    python tools/build_portable.py --run runs/az_regrow linux-arm64-cuda macos-arm64

便携 Python 来自 astral-sh/python-build-standalone；依赖用 pip 按目标平台下载现成的 wheel 装进去，
所以在一台 Linux 上就能打出 Windows / macOS 的包（只是没法在这里实际运行它们）。
输出在 dist/：Windows 是 .zip，macOS / Linux 是 .tar.gz（保留可执行权限和符号链接）。
"""
import argparse
import compileall
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_VER = "3.12"
TORCH = "torch==2.11.0"
NUMPY = "numpy>=2,<3"
PB_REPO = "astral-sh/python-build-standalone"
PB_TAG = "20261201"
PB_FULL = "3.12.16"

# pip 指定 --platform 时不会自动兼容更低的 manylinux 版本，要一个个列出来
LINUX_X64 = [f"manylinux_2_{v}_x86_64" for v in range(28, 16, -1)] + ["manylinux2014_x86_64", "linux_x86_64"]
LINUX_ARM = [f"manylinux_2_{v}_aarch64" for v in range(28, 16, -1)] + ["manylinux2014_aarch64", "manylinux2014_sbsa", "linux_aarch64"]
MAC_ARM = [f"macosx_{v}_0_{a}" for v in (15, 14, 13, 12, 11) for a in ("arm64", "universal2")]
CU = "https://download.pytorch.org/whl/cu128"
CPU = "https://download.pytorch.org/whl/cpu"

# 名字: (python-build-standalone 三元组, pip 平台标签, torch 的索引；None = PyPI, 是否 Windows)
TARGETS = {
    "windows-x64-cuda": ("x86_64-pc-windows-msvc", ["win_amd64"], CU, True),
    "windows-x64-cpu": ("x86_64-pc-windows-msvc", ["win_amd64"], CPU, True),
    "macos-arm64": ("aarch64-apple-darwin", MAC_ARM, None, False),
    "linux-x64-cuda": ("x86_64-unknown-linux-gnu", LINUX_X64, CU, False),
    "linux-arm64-cuda": ("aarch64-unknown-linux-gnu", LINUX_ARM, CU, False),
}

# 项目里要带上的文件（git 跟踪的文件，去掉只在开发时用、要额外依赖的工具）
SKIP = ("tools/gen_cosy_voices.py", "tools/build_samples.py", "tools/regen_check.py", "tools/tunnel.py",
        "tools/build_portable.py", ".gitignore")

README = """中国象棋 AlphaZero 绿色版
========================

不用安装：双击启动脚本，浏览器会自动打开对局页面（http://127.0.0.1:8000，端口被占就往后顺延）。

  Windows ：双击 start_windows.bat
  macOS   ：双击 start_mac.command（第一次被拦就 右键 → 打开）

启动后：
  - 点左侧「🎮 和 AI 下棋」就能和 AI 下棋；
  - 点「开始训练」让两个 AI 继续自我对弈学习（默认不自动开始，免得占满电脑）；
  - 关掉黑色的命令行窗口（或按 Ctrl+C）就退出，退出时自动存档。

设备会自动选：Apple 芯片的 Mac 用 GPU（MPS）；带 CUDA 的版本在有 NVIDIA 显卡时用显卡；其余用 CPU。
（通用版里 Windows 带的是 CPU 版 PyTorch，只用 CPU：下棋没问题，训练会慢不少。）
存档和训练记录都在 runs/az 里，整个文件夹拷到别处照样能接着用。

可以在启动脚本后面加参数（在命令行里运行时）：
  --lan          允许同一局域网的朋友联机对局（第一次可能会弹防火墙提示）
  --autostart    启动就开始训练
  --port 8100    指定端口
  --workers 6    自我对弈进程数（默认 CPU 核数 − 2）
环境变量 CHESS_DEVICE=cpu 可以强制用 CPU（GPU 出问题时用）。

这个包里带的网络：{arch}，第 {it} 轮（累计 {games} 盘自我对弈）。
平台：{target}
"""


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def fetch_python(triple, cache):
    name = f"cpython-{PB_FULL}+{PB_TAG}-{triple}-install_only.tar.gz"
    path = os.path.join(cache, name)
    if not os.path.exists(path):
        url = f"https://github.com/{PB_REPO}/releases/download/{PB_TAG}/{name}"
        print("下载", url, flush=True)
        tmp = path + ".part"
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, path)
    return path


def site_packages(pydir, windows):
    return os.path.join(pydir, "Lib", "site-packages") if windows else \
        os.path.join(pydir, "lib", f"python{PY_VER}", "site-packages")


# 目标平台的环境标记：pip 用 --platform 时仍按本机判断依赖条件（例如 platform_system == "Linux"），
# 所以 torch 先 --no-deps 装，再按目标平台自己算它的依赖
MARKER_ENV = {
    "windows": {"sys_platform": "win32", "platform_system": "Windows", "os_name": "nt", "platform_machine": "AMD64"},
    "macos": {"sys_platform": "darwin", "platform_system": "Darwin", "os_name": "posix", "platform_machine": "arm64"},
    "linux-x64": {"sys_platform": "linux", "platform_system": "Linux", "os_name": "posix", "platform_machine": "x86_64"},
    "linux-arm64": {"sys_platform": "linux", "platform_system": "Linux", "os_name": "posix",
                    "platform_machine": "aarch64"},
}


def marker_env(target):
    key = "windows" if target.startswith("windows") else "macos" if target.startswith("macos") else \
        "linux-arm64" if "arm64" in target else "linux-x64"
    return dict(MARKER_ENV[key], python_version=PY_VER, python_full_version=PB_FULL, implementation_name="cpython",
                platform_python_implementation="CPython", extra="")


def torch_requires(site, env):
    from pip._vendor.packaging.requirements import Requirement
    meta = glob.glob(os.path.join(site, "torch-*.dist-info", "METADATA"))[0]
    out = []
    with open(meta, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("Requires-Dist:"):
                continue
            r = Requirement(line.split(":", 1)[1].strip())
            if r.marker is None or r.marker.evaluate(env):
                out.append(f"{r.name}{r.specifier}")
    return out


def pip_install(target, platforms, index, cache, env):
    base = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
            "--target", target, "--only-binary=:all:", "--python-version", PY_VER,
            "--implementation", "cp", "--abi", f"cp{PY_VER.replace('.', '')}", "--cache-dir", cache,
            "--upgrade"]
    for p in platforms:
        base += ["--platform", p]
    idx = ["--index-url", index, "--extra-index-url", "https://pypi.org/simple"] if index else []
    suffix = "+cu128" if index == CU else "+cpu" if index == CPU else ""
    run(base + idx + ["--no-deps", TORCH + suffix, NUMPY])
    deps = torch_requires(target, env)
    print("torch 依赖（按目标平台）：", " ".join(deps), flush=True)
    run(base + idx + deps)


def copy_project(dst):
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    files.append("launch.py")
    for f in sorted(set(files)):
        if f in SKIP or not os.path.exists(os.path.join(ROOT, f)):
            continue
        os.makedirs(os.path.dirname(os.path.join(dst, f)) or dst, exist_ok=True)
        shutil.copy2(os.path.join(ROOT, f), os.path.join(dst, f))


def seed_run(src, dst):
    """只带最新网络：去掉优化器状态（Adam 的两份动量，占存档的 2/3）、训练曲线、历史快照、天梯和锚点数据。
    weights.pt 也不带，启动时会从存档重新写出来。"""
    import torch
    os.makedirs(dst, exist_ok=True)
    ck = torch.load(os.path.join(src, "ckpt.pt"), map_location="cpu", weights_only=False)
    for key in ("red", "black"):
        ck[key] = {"net": ck[key]["net"]}
    torch.save(ck, os.path.join(dst, "ckpt.pt"))
    from model import arch_of
    ch, bl, _ = arch_of(ck["red"]["net"])
    return {"arch": f"{ch}×{bl}", "it": ck["iteration"], "games": f"{ck['total_games']:,}"}


# 通用版：一个文件夹里放各系统各自的便携 Python（只用 CPU 版 PyTorch；Mac 版自带 Apple GPU 加速），
# 代码和存档只放一份，在哪个系统上就双击哪个启动脚本
UNIVERSAL = {   # 子目录: 单平台目标里借用的设置
    "macos-arm64": "macos-arm64",
    "windows-x64": "windows-x64-cpu",
}
TARGETS["linux-x64-cpu"] = ("x86_64-unknown-linux-gnu", LINUX_X64, CPU, False)
TARGETS["linux-arm64-cpu"] = ("aarch64-unknown-linux-gnu", LINUX_ARM, CPU, False)


def bat(py):
    return ('@echo off\nchcp 65001 >nul\ncd /d "%~dp0"\ntitle 中国象棋 AlphaZero（关掉这个窗口就退出）\n'
            f'"{py}" -X utf8 launch.py %*\npause\n')


def sh(py, mac):
    head = '#!/bin/bash\n# 中国象棋 AlphaZero 绿色版：关掉这个终端窗口就退出\nDIR="$(cd "$(dirname "$0")" && pwd)"\ncd "$DIR"\n'
    if mac:   # 解除下载隔离，否则内置的 python 会被拦；解压工具丢了可执行权限也补上
        head += 'xattr -dr com.apple.quarantine "$DIR" 2>/dev/null\n'
    return head + py + '\nchmod +x "$PY" 2>/dev/null\n"$PY" -X utf8 launch.py "$@"\n' \
        'echo; read -n 1 -s -r -p "已退出，按任意键关闭窗口"\n'


def write_file(path, text, crlf=False, exe=False):
    with open(path, "w", encoding="utf-8", newline="\r\n" if crlf else "\n") as f:
        f.write(text)
    if exe:
        os.chmod(path, 0o755)


def write_launchers(dst, windows):
    if windows:
        write_file(os.path.join(dst, "start_windows.bat"), bat("python\\python.exe"), crlf=True)
        return
    write_file(os.path.join(dst, "start_mac.command"), sh('PY=./python/bin/python3.12', True), exe=True)
    write_file(os.path.join(dst, "start_linux.sh"), sh('PY=./python/bin/python3.12', False), exe=True)


def write_universal_launchers(dst):
    write_file(os.path.join(dst, "start_windows.bat"), bat("runtime\\windows-x64\\python\\python.exe"), crlf=True)
    write_file(os.path.join(dst, "start_mac.command"),
               sh('[ "$(uname -m)" = arm64 ] || { echo "只支持 Apple 芯片（M1/M2/M3/M4）的 Mac"; read -n 1; exit 1; }\n'
                  'PY=./runtime/macos-arm64/python/bin/python3.12', True), exe=True)


def install_runtime(target, dest, cache):
    """把 target 的便携 Python + 依赖装到 dest/python。"""
    triple, platforms, index, windows = TARGETS[target]
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fetch_python(triple, cache)) as t:
        t.extractall(dest, filter="tar" if hasattr(tarfile, "data_filter") else None)   # → dest/python
    sp = site_packages(os.path.join(dest, "python"), windows)
    pip_install(sp, platforms, index, os.path.join(cache, "pip"), marker_env(target))


def pack_zip(src_dir, out):
    """zip 里保留可执行权限和符号链接（macOS / Linux 解压后能直接运行）。"""
    name = os.path.basename(src_dir)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for d, dirs, fs in os.walk(src_dir):
            for f in fs + [x for x in dirs if os.path.islink(os.path.join(d, x))]:
                p = os.path.join(d, f)
                arc = os.path.join(name, os.path.relpath(p, src_dir))
                st = os.lstat(p)
                if os.path.islink(p):
                    zi = zipfile.ZipInfo(arc)
                    zi.create_system = 3
                    zi.external_attr = (0o120777 << 16)
                    z.writestr(zi, os.readlink(p))
                else:
                    zi = zipfile.ZipInfo.from_file(p, arc)
                    zi.create_system = 3
                    zi.external_attr = (st.st_mode & 0xFFFF) << 16
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    with open(p, "rb") as fh, z.open(zi, "w", force_zip64=True) as w:
                        shutil.copyfileobj(fh, w, 1 << 20)
    return out


def pack(src_dir, out_base, windows):
    if windows:
        return pack_zip(src_dir, out_base + ".zip")
    out = out_base + ".tar.gz"
    run(["tar", "-C", os.path.dirname(src_dir), "-I", "pigz" if shutil.which("pigz") else "gzip",
         "-cf", out, os.path.basename(src_dir)])
    return out


def build(target, run_dir, dist, cache, version):
    name = f"xiangqi-az-{version}-{target}"
    dst = os.path.join(dist, name)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    if target == "universal":
        for sub, t in UNIVERSAL.items():
            install_runtime(t, os.path.join(dst, "runtime", sub), cache)
        write_universal_launchers(dst)
        windows, label = False, "通用版（Windows x64 / macOS Apple 芯片）"
    else:
        windows = TARGETS[target][3]
        install_runtime(target, dst, cache)
        write_launchers(dst, windows)
        label = target
    copy_project(dst)
    info = seed_run(run_dir, os.path.join(dst, "runs", "az"))
    write_file(os.path.join(dst, "README.txt"), README.format(target=label, **info), crlf=windows or target == "universal")
    # 预编译 .pyc（字节码和平台无关，只要 Python 小版本相同）：首次启动更快
    compileall.compile_dir(dst, quiet=1, workers=0, legacy=False,
                           rx=__import__("re").compile(r"[\\/](test|tests)[\\/]"))
    out = pack_zip(dst, os.path.join(dist, name) + ".zip") if target == "universal" else \
        pack(dst, os.path.join(dist, name), windows)
    size = os.path.getsize(out) / 2 ** 20
    print(f"完成 {out}（{size:.0f} MB）", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", default=["universal"], help="universal（默认）或单平台："+", ".join(TARGETS))
    ap.add_argument("--run", default="runs/az", help="把哪个存档目录的最新网络带进包里")
    ap.add_argument("--dist", default=os.path.join(ROOT, "dist"))
    ap.add_argument("--keep", action="store_true", help="保留解压后的目录（默认打完包就删，省空间）")
    args = ap.parse_args()
    sys.path.insert(0, ROOT)
    version = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True).stdout.strip() or "dev"
    cache = os.path.join(args.dist, ".cache")
    os.makedirs(cache, exist_ok=True)
    done = {}
    for t in args.targets:
        done[t] = build(t, os.path.join(ROOT, args.run) if not os.path.isabs(args.run) else args.run,
                        args.dist, cache, version)
        if not args.keep:
            shutil.rmtree(os.path.join(args.dist, f"xiangqi-az-{version}-{t}"), ignore_errors=True)
    print(json.dumps(done, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

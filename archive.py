"""对局与事件的长期存档（按天分文件的 jsonl.gz，只追加、不删除）。

runs/<实验>/archive/
    selfplay_YYYYMMDD.jsonl.gz   每盘自我对弈：着法、每步搜索评估、事后复盘值、结果
    detail_YYYYMMDD.jsonl.gz     抽样的完整分析记录（候选着法、访问占比、网络直觉……）
    human_YYYYMMDD.jsonl.gz      人机对局（完整记录）
    elo_YYYYMMDD.jsonl.gz        Elo 天梯对局
    events_YYYYMMDD.jsonl.gz     人为操作日志（调参、冻结、回滚、快照……）

着法用 ICCS 坐标记法：列 a–i（红方从左到右），行 0–9（红方底线为 0），如 h2e2 = 炮二平五。
"""
import gzip
import json
import os
import threading
import time

FILES = "abcdefghi"


def iccs(m):
    fr, to = divmod(m, 90)
    return f"{FILES[fr % 9]}{9 - fr // 9}{FILES[to % 9]}{9 - to // 9}"


def from_iccs(s):
    fr = (9 - int(s[1])) * 9 + FILES.index(s[0])
    to = (9 - int(s[3])) * 9 + FILES.index(s[2])
    return fr * 90 + to


def compact_moves(moves):
    return " ".join(iccs(m) for m in moves)


class Archive:
    def __init__(self, run_dir):
        self.dir = os.path.join(run_dir, "archive")
        os.makedirs(self.dir, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, kind, obj):
        path = os.path.join(self.dir, f"{kind}_{time.strftime('%Y%m%d')}.jsonl.gz")
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self.lock, gzip.open(path, "at", encoding="utf-8") as f:
            f.write(line)

    def size_mb(self):
        try:
            return sum(e.stat().st_size for e in os.scandir(self.dir)) / 1e6
        except FileNotFoundError:
            return 0.0


def read(run_dir, kind):
    """按时间顺序逐条读取某类存档。"""
    d = os.path.join(run_dir, "archive")
    for name in sorted(os.listdir(d)):
        if name.startswith(kind + "_") and name.endswith(".jsonl.gz"):
            try:
                with gzip.open(os.path.join(d, name), "rt", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            yield json.loads(line)
            except (EOFError, OSError, ValueError):
                continue   # 进程被强制结束时文件末尾可能不完整，跳过即可

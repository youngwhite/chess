"""集中式 GPU 推理服务：所有自我对弈进程把待评估的局面发到这里，凑成大批一起算。

为什么需要它：每个 worker 各自持有一个 CUDA 上下文时，GPU 要在十几个进程之间来回切换，
开销很大；集中到一个进程后只有一个上下文，批次也更大。

通信内容尽量小：
    请求 (wid, owner, boards int8 (B,90), sides, plies, nocaps, 合法着法拼接, 每个局面的着法数)
    回复 (合法着法上的先验概率拼接 float32, 价值 float32 (B,))
局面在服务端编码（encode_batch），只回传合法着法上的概率，不回传 8100 维 logits。
"""
import os
import queue
import time

import numpy as np
import torch

from model import Net, encode_batch
from xiangqi import BLACK, RED


def pack_request(wid, owner, games):
    boards = np.array([g.board for g in games], np.int8)
    sides = np.array([g.side for g in games], np.int8)
    plies = np.array([g.ply for g in games], np.float32)
    nocaps = np.array([g.no_capture for g in games], np.float32)
    legals = [np.array(g.legal_moves(), np.int32) for g in games]
    counts = np.array([len(lg) for lg in legals], np.int32)
    return (wid, owner, boards, sides, plies, nocaps, np.concatenate(legals), counts), legals


class InferClient:
    """worker 端：把 SelfPlay.evaluate 的工作交给推理服务。"""

    def __init__(self, wid, req_q, resp_q, stop_ev):
        self.wid, self.req_q, self.resp_q, self.stop_ev = wid, req_q, resp_q, stop_ev

    def __call__(self, owner, games):
        req, legals = pack_request(self.wid, owner, games)
        self.req_q.put(req)
        while True:
            try:
                pri, vals = self.resp_q.get(timeout=1.0)
                break
            except queue.Empty:
                if self.stop_ev.is_set():
                    raise SystemExit
        out, off = [], 0
        for lg in legals:
            n = len(lg)
            out.append((lg.astype(np.int64), pri[off:off + n]))
            off += n
        return out, vals.tolist()


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _seg_softmax(x, counts):
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    mx = np.maximum.reduceat(x, starts)
    e = np.exp(x - np.repeat(mx, counts))
    s = np.add.reduceat(e, starts)
    return (e / np.repeat(s, counts)).astype(np.float32)


def server_main(cfg, weights_path, req_q, resp_qs, stop_ev, n_clients=None, in_thread=False):
    """resp_qs: 全部 worker 的回复队列（按 wid 索引）；n_clients: 本服务负责的 worker 数。

    可以作为独立进程运行，也可以作为主进程里的线程运行（in_thread=True）。

    作为线程时和训练共用同一个 CUDA 上下文，用自己的 CUDA 流，GPU 上两边的计算可以重叠；
    独立进程则要和训练进程轮流使用 GPU（时间片切换），互相拖慢。
    """
    dev = torch.device(cfg.get("infer_device", "cuda"))
    if not in_thread:
        torch.set_num_threads(2)
        if dev.type == "cuda":   # 统一内存的机器上一定要设显存上限
            torch.cuda.set_per_process_memory_fraction(cfg.get("infer_mem_frac", 0.05))
    stream = torch.cuda.Stream(dev) if dev.type == "cuda" else None
    from mcts import load_weights
    # bf16 权重 + channels_last：这台机器上前向快 2 倍多，先验概率误差 ~1e-3，对搜索无影响
    half = dev.type == "cuda" and cfg.get("infer_bf16", True)
    dtype = torch.bfloat16 if half else torch.float32
    fmt = torch.channels_last if half else torch.contiguous_format
    nets = {sd: Net(cfg["channels"], cfg["blocks"], in_planes=17, value_tanh=True).to(dev).eval()
                .to(dtype).to(memory_format=fmt) for sd in (RED, BLACK)}
    from model import net_from_state
    make = lambda sd: net_from_state(sd).to(dev).eval().to(dtype).to(memory_format=fmt)   # 网络扩大后按新结构重建
    mtime = load_weights(nets, weights_path, None, make)
    max_plies, nc_limit = float(cfg["max_plies"]), float(cfg["no_capture"])
    max_reqs = n_clients or len(resp_qs)
    wait = cfg.get("infer_wait_ms", 1.0) / 1000.0
    while not stop_ev.is_set():
        try:
            reqs = [req_q.get(timeout=0.5)]
        except queue.Empty:
            continue
        # 稍等片刻，尽量把其它 worker 的请求凑进同一批
        deadline = time.time() + wait
        while len(reqs) < max_reqs:
            try:
                reqs.append(req_q.get_nowait())
            except queue.Empty:
                if time.time() >= deadline:
                    break
                time.sleep(0.0002)
        mtime = load_weights(nets, weights_path, mtime, make)
        for owner in (RED, BLACK):
            grp = [r for r in reqs if r[1] == owner]
            if not grp:
                continue
            boards = np.concatenate([r[2] for r in grp])
            sides = np.concatenate([r[3] for r in grp])
            plies = np.concatenate([r[4] for r in grp])
            nocaps = np.concatenate([r[5] for r in grp])
            moves = np.concatenate([r[6] for r in grp])
            counts = np.concatenate([r[7] for r in grp])
            x = torch.from_numpy(encode_batch(boards, sides, plies, nocaps, max_plies, nc_limit))
            rows = np.repeat(np.arange(len(counts)), counts)
            with torch.no_grad(), torch.cuda.stream(stream) if stream is not None else _nullctx():
                logits, v = nets[owner](x.to(dev, non_blocking=True).to(dtype).contiguous(memory_format=fmt))
                g = logits[torch.from_numpy(rows).to(dev), torch.from_numpy(moves.astype(np.int64)).to(dev)]
                g, v = g.float().cpu().numpy(), v.float().cpu().numpy()
            pri = _seg_softmax(g, counts)
            mo, bo = 0, 0
            for r in grp:
                b, m = len(r[7]), int(r[7].sum())
                resp_qs[r[0]].put((pri[mo:mo + m], v[bo:bo + b]))
                mo += m
                bo += b

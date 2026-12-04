"""只重新生成“将军”这一句，要“杀伐果决”：短、起音猛、两个字都响、收得干脆。

    .cosyvoice/venv/bin/python tools/regen_check.py

做法：
- 语气指令要求斩钉截铁、不拖音；同时用模型自带的语速参数（1.0 / 1.2 / 1.35）提速，
  这是在声学层面提速，不是事后变速，不会有“快放”的电子味；
- 写法用“江军！”（同音字逼出两个一声 jiāng jūn，避免读成“将领”的 jiàng）和“将军！”；
- 每个候选都要通过：
  字：whisper 识别出“将军”（按拼音比对）
  调：第一个字音高不往下掉（一声）
  短：有声部分 0.28~0.55 秒
  猛：起音（从出声到接近最响）≤ 50 毫秒
  满：两个字都要响，弱的那个字峰值不低于强的 45%（真人喊也是一轻一重）
  收：最后一个字从最响到收尾 ≤ 160 毫秒，不拖尾音
  沉：音高中位数 < 225Hz，不尖
- 合格的里面按“短促 × 响亮 × 低沉”打分挑一版，去掉首尾静音、统一音量，
  写入 static/voice/<音色>/check.wav（第一次运行时把原文件备份为 check_old.wav）。
"""
import os
import random
import shutil
import sys

import numpy as np
import torch
import torchaudio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CV = os.path.join(ROOT, ".cosyvoice")
sys.path[:0] = [os.path.join(CV, "CosyVoice"), os.path.join(CV, "CosyVoice", "third_party", "Matcha-TTS")]
from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "tools"))
from gen_cosy_voices import pinyin_of  # noqa: E402

MODEL = os.path.join(CV, "models", "CosyVoice2-0.5B")
OUT = os.path.join(ROOT, "static", "voice")
TMP = os.path.join(CV, "tmp_check")
TEXTS = ["江军！", "将军！"]
SPEEDS = [1.0, 1.2, 1.35]
SEEDS = 5
VOICES = [
    ("cv_caster", "yunjian", "像武将阵前厉声断喝一样，斩钉截铁、短促有力，干脆利落地喝出来，不拖音"),
]


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def trim(x, sr, head=0.01, tail=0.04):
    thr = max(0.01, np.abs(x).max() * 0.05)
    idx = np.where(np.abs(x) > thr)[0]
    a = max(0, idx[0] - int(head * sr))
    b = min(len(x), idx[-1] + int(tail * sr))
    return x[a:b]


def f0_track(x, sr):
    frame, hop = int(0.04 * sr), int(0.01 * sr)
    out = []
    for i in range(0, len(x) - frame, hop):
        seg = x[i:i + frame] - x[i:i + frame].mean()
        if np.sqrt((seg ** 2).mean()) < 0.02:
            out.append(0.0)
            continue
        ac = np.correlate(seg, seg, "full")[frame - 1:]
        lo, hi = int(sr / 400), int(sr / 60)
        k = lo + int(np.argmax(ac[lo:hi]))
        out.append(sr / k if ac[k] > 0.3 * ac[0] else 0.0)
    return np.array(out)


def envelope(x, sr):
    w = int(0.01 * sr)
    return np.array([np.sqrt((x[i:i + w] ** 2).mean()) for i in range(0, len(x) - w, w)])


def analyse(x, sr):
    """返回各项指标（时间单位：秒）。"""
    y = trim(x, sr, 0, 0)
    dur = len(y) / sr
    rms = float(np.sqrt((y ** 2).mean()))
    env = envelope(y, sr)
    peak = env.max() if len(env) else 0
    # 起音：从开头到第一次达到最响的 70%
    attack = float(np.argmax(env >= 0.7 * peak)) * 0.01 if peak > 0 else 9
    # 两个字：在包络中段找最低谷作为分界
    n = len(env)
    if n >= 10:
        mid = n // 4 + int(np.argmin(env[n // 4: 3 * n // 4]))
        p1, p2 = env[:mid].max(), env[mid:].max()
        balance = float(min(p1, p2) / max(p1, p2))
        last = env[mid:]
        k = int(np.argmax(last))
        below = np.where(last[k:] < 0.1 * last[k])[0]
        release = (below[0] if len(below) else len(last) - k) * 0.01
    else:
        balance, release = 0.0, 9
    f0 = f0_track(y, sr)
    voiced = f0[f0 > 0]
    med = float(np.median(voiced)) if len(voiced) else 0.0
    first, gap, started = [], 0, False
    for v in f0:
        if v > 0:
            started, gap = True, 0
            first.append(v)
        elif started:
            gap += 1
            if gap >= 2:
                break
    first = np.array(first)
    if len(first) >= 6:
        m = len(first)
        slope = float(np.median(first[int(m * .55):int(m * .85)]) / np.median(first[int(m * .15):int(m * .45)]) - 1)
    else:
        slope = 0.0 if len(first) >= 3 and np.std(first) / np.mean(first) < 0.08 else -1.0
    return dict(dur=dur, rms=rms, attack=attack, balance=balance, release=release, med=med, slope=slope)


def main():
    import whisper
    asr = whisper.load_model("small")
    model = AutoModel(model_dir=MODEL)
    sr = model.sample_rate
    os.makedirs(TMP, exist_ok=True)
    target = pinyin_of("将军")
    for vid, ref, instruct in VOICES:
        ref_wav = os.path.join(CV, "refs", ref + ".wav")
        good = []
        for ti, text in enumerate(TEXTS):
            for sp in SPEEDS:
                for s in range(SEEDS):
                    seed_all(3000 + s)
                    out = None
                    for j in model.inference_instruct2(text, instruct + "<|endofprompt|>", ref_wav, stream=False, speed=sp):
                        out = j["tts_speech"] if out is None else torch.cat([out, j["tts_speech"]], dim=1)
                    x = out.squeeze().numpy()
                    tmp = os.path.join(TMP, f"{vid}_{ti}_{sp}_{s}.wav")
                    torchaudio.save(tmp, out, sr)
                    heard = asr.transcribe(tmp, language="zh", fp16=False)["text"].strip()
                    a = analyse(x, sr)
                    checks = {
                        "字": target in pinyin_of(heard),
                        "调": a["slope"] > -0.08,
                        "短": 0.28 <= a["dur"] <= 0.55,
                        "猛": a["attack"] <= 0.05,
                        "满": a["balance"] >= 0.45,
                        "收": a["release"] <= 0.16,
                        "沉": 0 < a["med"] < 225,
                    }
                    ok = all(checks.values())
                    flags = "".join(k if v else "·" for k, v in checks.items())
                    print(f"{vid} “{text}” 语速{sp} 种子{s}: 听成“{heard}” 有声{a['dur']:.2f}s 起音{a['attack'] * 1000:.0f}ms "
                          f"收尾{a['release'] * 1000:.0f}ms 两字比{a['balance']:.2f} 音高{a['med']:.0f}Hz 首字{a['slope']:+.0%} "
                          f"[{flags}] {'✓' if ok else ''}", flush=True)
                    if ok:
                        score = a["rms"] * (0.5 / a["dur"]) * (180 / max(a["med"], 120)) * (0.5 + a["balance"])
                        good.append((score, tmp, x, a))
        if not good:
            print(f"✗ {vid}：没有完全合格的版本，保留原文件")
            continue
        good.sort(key=lambda g: -g[0])
        _, path, x, a = good[0]
        y = trim(x, sr)
        y = y / (np.abs(y).max() + 1e-9) * 0.89          # 统一峰值，不削波
        fade = int(0.02 * sr)
        y[-fade:] *= np.linspace(1, 0, fade)
        d = os.path.join(OUT, vid)
        dst = os.path.join(d, "check.wav")
        if os.path.exists(dst) and not os.path.exists(os.path.join(d, "check_old.wav")):
            shutil.copy(dst, os.path.join(d, "check_old.wav"))
        torchaudio.save(dst, torch.from_numpy(y).float().unsqueeze(0), sr)
        print(f"✓ {vid}：选用 {os.path.basename(path)}，有声 {a['dur']:.2f}s，文件总长 {len(y) / sr:.2f}s（合格 {len(good)} 版）", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()

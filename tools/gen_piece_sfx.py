"""用物理建模生成“木棋子拍在木棋盘上”的落子 / 吃子音效。

    python3 tools/gen_piece_sfx.py

输出 static/sfx/move_1..6.wav 和 capture_1..6.wav（44.1kHz 16bit 单声道），网页每次随机挑一个播放。
全部由代码算出来，不用任何外部录音，可以随项目分发。

声音的组成（都由同一次“碰撞”激发，所以是一声，不是一串）：
1. 碰撞力：硬木对硬木，接触时间不到 1 毫秒的半正弦脉冲。接触越短，声音越脆。
2. 棋子本身的振动：一块直径约 3.5 厘米的实木圆片，固有频率在 2~7kHz，木头阻尼大，10~30 毫秒就衰减完。
   这部分决定“清脆”。
3. 棋盘的振动：厚木板，振动模态很密，用“按频段衰减的噪声”来模拟，低频衰减慢、高频衰减快；
   另加两个最低的板模态（一百多到两百多赫兹），决定“厚实”。
4. 撞击瞬间的“咔”：碰撞力的变化率经过高通，是耳朵听到的那一下尖锐起音。

吃子：要和落子一听就分得开，所以是前后两下——
1. “咔”：拿起的棋子先磕到被吃的棋子上。只有两枚棋子的振动，没有棋盘，音高更高、更硬、更短；
2. 隔约 50 毫秒，再重重“啪”在棋盘上：比落子更用力，棋盘低频更多，更沉。
"""
import os
import wave

import numpy as np

SR = 44100
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "static", "sfx")
LEN = 0.28


def t_axis(n):
    return np.arange(n) / SR


def band_noise(n, lo, hi, rng):
    """[lo, hi] 频段的白噪声（频域裁剪，边缘做余弦过渡）。"""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    w = np.clip((f - lo * 0.8) / (lo * 0.4 + 1e-9), 0, 1) * np.clip((hi * 1.2 - f) / (hi * 0.4), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    out = np.fft.irfft(spec * w, n)
    return out / (np.abs(out).max() + 1e-12)


def modes(n, freqs, decays, amps, rng):
    t = t_axis(n)
    y = np.zeros(n)
    for f, d, a in zip(freqs, decays, amps):
        y += a * np.exp(-t / d) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return y


def board_ir(n, rng, low=1.0):
    """棋盘：频段越低，衰减越慢。"""
    t = t_axis(n)
    bands = [  # (低, 高, 衰减时间常数, 音量)
        (90, 220, 0.034, 0.55 * low),
        (220, 520, 0.026, 0.75),
        (520, 1200, 0.018, 0.70),
        (1200, 2800, 0.010, 0.45),
        (2800, 7000, 0.006, 0.25),
    ]
    y = np.zeros(n)
    for lo, hi, d, a in bands:
        y += a * band_noise(n, lo, hi, rng) * np.exp(-t / d)
    # 两个最低的板模态：给“厚度”
    y += modes(n, [rng.uniform(135, 160), rng.uniform(225, 260)], [0.032, 0.025], [0.5 * low, 0.35 * low], rng)
    return y


def piece_ir(n, rng, base):
    """实木圆片的弯曲振动：非谐和的几个高频模态，阻尼大。"""
    ratios = [1.0, 1.59, 2.14, 2.83, 3.61]
    decays = [0.022, 0.016, 0.011, 0.008, 0.005]
    amps = [1.0, 0.75, 0.55, 0.38, 0.22]
    jitter = rng.uniform(0.98, 1.02, len(ratios))
    return modes(n, [base * r * j for r, j in zip(ratios, jitter)], decays, amps, rng)


def contact(dur, force):
    m = max(2, int(dur * SR))
    return force * np.sin(np.pi * np.arange(m) / m)


def hit(rng, *, contact_ms, force, piece_base, piece_gain, board_gain, low, snap, extra_piece=None):
    n = int(LEN * SR)
    ir = board_gain * board_ir(n, rng, low) + piece_gain * piece_ir(n, rng, piece_base)
    if extra_piece:   # 吃子：被吃的那枚棋子同时被撞响
        ir += extra_piece * piece_ir(n, rng, piece_base * rng.uniform(1.08, 1.15))
    c = contact(contact_ms / 1000, force)
    y = np.convolve(c, ir)[:n]
    # 撞击瞬间的“咔”：力的变化率（高频），极短
    click = np.zeros(n)
    dc = np.diff(c, prepend=0)
    click[:len(dc)] = dc
    click = np.convolve(click, band_noise(256, 3000, 12000, rng) * np.exp(-np.arange(256) / 18))[:n]
    y = y / (np.abs(y).max() + 1e-12) + snap * click / (np.abs(click).max() + 1e-12)
    # 轻微的软削波：让起音更“结实”
    y = np.tanh(1.3 * y) / np.tanh(1.3)
    # 尾部淡出
    fade = int(0.04 * SR)
    y[-fade:] *= np.linspace(1, 0, fade) ** 2
    return y


def clack(rng, n):
    """两枚棋子相撞的“咔”：两个木圆片的高频振动，接触极短，没有棋盘。"""
    base = rng.uniform(2900, 3300)
    ir = piece_ir(n, rng, base) + 0.8 * piece_ir(n, rng, base * rng.uniform(1.1, 1.18))
    c = contact(rng.uniform(0.25, 0.35) / 1000, 1.0)
    y = np.convolve(c, ir)[:n]
    y += 0.6 * band_noise(n, 4000, 12000, rng) * np.exp(-t_axis(n) / 0.002) * np.abs(y).max()
    return y / (np.abs(y).max() + 1e-12)


def capture(rng):
    """吃子：先“咔”（两子相撞），隔约 50 毫秒再重重“啪”在棋盘上。"""
    n = int(LEN * SR)
    slam = hit(rng, contact_ms=rng.uniform(0.9, 1.2), force=1.8, piece_base=rng.uniform(1750, 1950),
               piece_gain=0.55, board_gain=1.35, low=2.0, snap=0.4)
    gap = int(rng.uniform(0.045, 0.06) * SR)
    y = np.zeros(gap + n)
    y[:n] += 0.75 * clack(rng, n)
    y[gap:] += slam
    return y


def save(path, y, peak):
    y = y / (np.abs(y).max() + 1e-12) * peak
    data = (y * 32767).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data)


def describe(y):
    """频谱重心、-40dB 衰减时间，方便核对。"""
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / SR)
    centroid = float((spec * f).sum() / spec.sum())
    env = np.abs(y)
    above = np.where(env > env.max() * 0.01)[0]
    return centroid, above[-1] / SR * 1000


def pick(make, lo, hi, want=6, tries=60):
    """生成一批候选，只留频谱重心在 [lo, hi] 之间的，保证几个版本音色一致、只有细微差别。"""
    kept = []
    for k in range(tries):
        y = make(np.random.default_rng(k))
        c, d = describe(y)
        if lo <= c <= hi:
            kept.append((y, c, d))
            if len(kept) == want:
                break
    assert len(kept) == want, f"只找到 {len(kept)} 个合格版本"
    return kept


def main():
    os.makedirs(OUT, exist_ok=True)
    move = lambda rng: hit(rng, contact_ms=rng.uniform(0.55, 0.8), force=1.0, piece_base=rng.uniform(2050, 2350),
                           piece_gain=0.55, board_gain=1.0, low=1.0, snap=0.35)
    for name, make, lo, hi, peak in [("move", move, 1750, 2100, 0.80), ("capture", capture, 2500, 2850, 0.95)]:
        for i, (y, c, d) in enumerate(pick(make, lo, hi)):
            save(os.path.join(OUT, f"{name}_{i + 1}.wav"), y, peak)
            print(f"{'落子' if name == 'move' else '吃子'} {i + 1}: 频谱重心 {c:.0f}Hz，-40dB 衰减 {d:.0f}ms")


if __name__ == "__main__":
    main()

"""用本地开源模型 CosyVoice2-0.5B（阿里通义，Apache-2.0）生成带情绪的“将军 / 绝杀 / 困毙”。

需要先按 README 准备好 .cosyvoice/（代码、Python 环境、模型、参考人声），然后：

    .cosyvoice/venv/bin/python tools/gen_cosy_voices.py

做法：
- 参考人声（.cosyvoice/refs/*.wav）决定嗓音音色，“语气指令”决定情绪；
- 每句话生成 SEEDS 次，用 whisper 识别核对说没说对字，再从对的里挑最有力（响度大、音高起伏大）的一版；
- 结果写到 static/voice/<音色>/<check|mate|stale>.wav，并合并进 static/voice/manifest.json（排在最前、设为默认）。
全程离线，不联网（whisper 小模型第一次使用时会下载一次）。
"""
import json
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

MODEL = os.path.join(CV, "models", "CosyVoice2-0.5B")
OUT = os.path.join(ROOT, "static", "voice")
# 只有两个字时模型发音容易跑偏（实验：“绝杀！”读对 1/8，“一步绝杀！”7/8；“困毙！”3/8，“困毙了！”6/8）
TEXTS = {"check": "将军！", "mate": "一步绝杀！", "stale": "困毙了！"}
TARGET = {"check": "将军", "mate": "绝杀", "stale": "困毙"}
SEEDS = 5

# (音色 id, 显示名, 参考人声, 语气指令)
CANDIDATES = [
    ("cv_caster", "游戏解说（本地情绪模型）", "yunjian", "像电竞游戏解说一样，用兴奋激动、充满力量的语气喊出来"),
]

# 按拼音（不带声调）比对：whisper 对短语音常写成同音字，比如“困毙”写成“困必 / 困避”
def pinyin_of(text):
    from pypinyin import lazy_pinyin
    return "".join(lazy_pinyin("".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")))


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def features(wav, sr):
    """去首尾静音后的时长、响度、音高起伏（越大越有“喊”的感觉）。"""
    x = wav.squeeze().numpy()
    thr = max(0.01, np.abs(x).max() * 0.05)
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return 0, 0, 0
    x = x[idx[0]:idx[-1] + 1]
    dur = len(x) / sr
    rms = float(np.sqrt((x ** 2).mean()))
    frame = int(0.04 * sr)
    f0 = []
    for i in range(0, len(x) - frame, frame // 2):
        seg = x[i:i + frame] - x[i:i + frame].mean()
        if np.sqrt((seg ** 2).mean()) < 0.02:
            continue
        ac = np.correlate(seg, seg, "full")[frame - 1:]
        lo, hi = int(sr / 400), int(sr / 60)
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.3 * ac[0]:
            f0.append(sr / k)
    spread = float(np.std(f0)) if len(f0) > 2 else 0.0
    return dur, rms, spread


def main():
    import whisper
    asr = whisper.load_model("small")   # base 对两个字的短语音太不准（校准时把标准的“将军”认成“较终”）
    model = AutoModel(model_dir=MODEL)
    sr = model.sample_rate
    os.makedirs(OUT, exist_ok=True)
    made = []
    for vid, label, ref, instruct in CANDIDATES:
        ref_wav = os.path.join(CV, "refs", ref + ".wav")
        d = os.path.join(OUT, vid)
        os.makedirs(d, exist_ok=True)
        ok_all = True
        for key, text in TEXTS.items():
            best = None
            for s in range(SEEDS):
                seed_all(1000 + s)
                out = None
                for j in model.inference_instruct2(text, instruct + "<|endofprompt|>", ref_wav, stream=False):
                    out = j["tts_speech"] if out is None else torch.cat([out, j["tts_speech"]], dim=1)
                tmp = os.path.join(d, f"_{key}_{s}.wav")
                torchaudio.save(tmp, out, sr)
                heard = asr.transcribe(tmp, language="zh", fp16=False)["text"]
                dur, rms, spread = features(out, sr)
                correct = pinyin_of(TARGET[key]) in pinyin_of(heard) and 0.3 <= dur <= 2.0
                score = (1 if correct else 0, rms * (1 + spread / 50))
                print(f"  {label} {key} 第{s + 1}次：识别“{heard.strip()}” 时长 {dur:.2f}s 响度 {rms:.3f} 起伏 {spread:.0f}Hz {'✓' if correct else '✗'}")
                if best is None or score > best[0]:
                    best = (score, tmp)
            final = os.path.join(d, key + ".wav")
            os.replace(best[1], final)
            for s in range(SEEDS):
                p = os.path.join(d, f"_{key}_{s}.wav")
                if os.path.exists(p):
                    os.remove(p)
            if best[0][0] == 0:
                ok_all = False
                print(f"  ⚠ {label} {key}：{SEEDS} 次都没识别出“{TARGET[key]}”，保留了相对最好的一版")
        if ok_all:
            made.append({"id": vid, "label": label, "cosy": True})
            print("✓", label)
        else:   # 有一句一次都没念对：整个语气不收录，免得播出错字
            shutil.rmtree(d, ignore_errors=True)
            print("✗ 不收录", label)
    mpath = os.path.join(OUT, "manifest.json")
    manifest = {"voices": []}
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)
    others = [v for v in manifest.get("voices", []) if not v.get("cosy")]
    manifest["voices"] = made + others
    if made:
        manifest["default"] = made[0]["id"]
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("默认音色:", manifest["default"])


if __name__ == "__main__":
    main()

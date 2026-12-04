"""从本机 GarageBand / Logic 自带的音色库里挑出真实录音，整理成落子、吃子、将军、绝杀用的采样。

    python3 tools/build_samples.py

输出到 local_samples/（只在本机使用，已加入 .gitignore，不要提交或分发这些文件——
它们来自 Apple 的音色库，允许在你自己的作品里使用，但不允许单独转发）。
没有 GarageBand 时网页会自动改用合成音效。
"""
import glob
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "local_samples")
LIBS = ["/Library/Application Support/GarageBand", "/Library/Application Support/Logic", "/Library/Audio/Apple Loops"]
WANT = {  # 输出名 → 原始文件名
    "wood1": "SS_Kit01_Woodblock.aif", "wood2": "SS_Kit02_Woodblock.aif", "wood3": "SS_Kit03_Woodblock.aif",
    "wood4": "SS_Kit04_Woodblock.aif", "wood5": "SS_Kit05_Woodblock.aif",
    "impact": "Impact_DeepTech_GB.aif", "boom": "Boom_PileDriver_GB.aif",
    "crash_short": "SS_Kit01_Crash.aif", "crash_big": "Crash_Seismic_GB.aif",
    "kick_heavy": "Kick_1_PileDriver_GB.aif", "kick_deep": "Kick_1_Seismic_GB.aif", "tom": "GB_Tasty808_Tom1.aif",
}


def find(name):
    for lib in LIBS:
        hits = glob.glob(os.path.join(lib, "**", name), recursive=True)
        if hits:
            return hits[0]
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    got = {}
    for key, name in WANT.items():
        src = find(name)
        if not src:
            print("没找到", name)
            continue
        dst = os.path.join(OUT, key + ".wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@44100", "-c", "1", src, dst], check=True, capture_output=True)
        got[key] = key + ".wav"
        print(f"{key:<12} ← {name}")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump({"samples": got}, f, ensure_ascii=False, indent=1)
    print(f"共 {len(got)} 个采样 → {OUT}")


if __name__ == "__main__":
    main()

"""日英 × 男女 × 高さ × 強さ の声を作って採点する。使い方: bench.py <say|voxcpm2|qwen3> [種の数]"""
import itertools
import json
import re
import statistics as st
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from score import acoustics, error_rate

HERE = Path(__file__).parent
CLI = HERE / "audiocpp" / "audiocpp_cli"
MODELS = HERE / "models"
LOCAL = HERE / "phrases.local.json"  # 手元だけで使う歌詞。あれば優先する（git には入らない）
PHRASES = json.loads((LOCAL if LOCAL.exists() else HERE / "phrases.json").read_text())

GENDER = {"male": "adult man", "female": "adult woman"}
PITCH = {"low": "very deep, low-pitched voice", "high": "bright, high-pitched voice"}
EFFORT = {"soft": "speaking softly and quietly", "shout": "shouting loudly with strong energy"}


def say_voice(gender, language):
    name = {"male": "Reed", "female": "Sandy"}[gender]
    locale = {"japanese": "ja_JP", "english": "en_US"}[language]
    listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    return next(m[1] for m in re.finditer(r"^(.+?)\s+(\w\w_\w\w)\s+#", listing, re.M) if m[1].startswith(name) and m[2] == locale)


# voxcpm2 と qwen3 は audio.cpp の説明書どおりに書いたもので、まだ実行していない
def command(engine, c, text, seed, out):
    style = f"{GENDER[c['gender']]}, {PITCH[c['pitch']]}, {EFFORT[c['effort']]}"
    if engine == "say":  # 強さは指定できない。採点の動作確認用
        base = {("male", "low"): 43, ("male", "high"): 50, ("female", "low"): 53, ("female", "high"): 60}[c["gender"], c["pitch"]]  # MIDI 番号
        return ["say", "-v", say_voice(c["gender"], c["language"]), "-o", out, "--data-format=LEI16@24000", f"[[pbas {base}]] {text}"]
    common = [CLI, "--task", "tts", "--backend", "metal", "--seed", str(seed), "--out", out]
    if engine == "voxcpm2":
        return [*common, "--family", "voxcpm2", "--model", MODELS / "voxcpm2-q8_0.gguf", "--text", f"({style}){text}"]
    if engine == "qwen3":
        lang = {"japanese": "ja", "english": "en"}[c["language"]]
        return [*common, "--family", "qwen3_tts", "--model", MODELS / "qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf", "--language", lang, "--instruct", style, "--text", text]
    raise SystemExit(f"知らないエンジン: {engine}")


def transcribe(wav, language):
    model = MODELS / "qwen3-asr-0.6b-q8_0.gguf"
    if not model.exists():
        return None
    lang = {"japanese": "ja", "english": "en"}[language]
    run = subprocess.run([CLI, "--task", "asr", "--family", "qwen3_asr", "--model", model, "--backend", "metal", "--language", lang, "--audio", wav], capture_output=True, text=True, check=True)
    return run.stdout.strip()


def main():
    engine, seeds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out = HERE.parent / "out" / "bench" / engine
    out.mkdir(parents=True, exist_ok=True)

    def one(condition):
        language, gender, pitch, effort, seed = condition
        c = dict(language=language, gender=gender, pitch=pitch, effort=effort)
        wav = out / f"{language}-{gender}-{pitch}-{effort}-{seed}.wav"
        began = time.perf_counter()
        subprocess.run(command(engine, c, PHRASES[language], seed, wav), check=True, capture_output=True)
        took = time.perf_counter() - began
        heard = transcribe(wav, language)
        return {**c, "seed": seed, **acoustics(wav), "render_s": took, "heard": heard,
                     "error": None if heard is None else error_rate(PHRASES[language], heard, language)}

    # 内蔵の声は軽いので並列。モデルは GPU とメモリを取り合い、時間も測れなくなるので 1 つずつ
    with ThreadPoolExecutor(4 if engine == "say" else 1) as pool:
        rows = list(pool.map(one, itertools.product(PHRASES, GENDER, PITCH, EFFORT, range(seeds))))
    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    report(rows)


def report(rows):
    print("| 言語 | 性別 | 高さ | 強さ | 高さ Hz | 張り dB | 秒 | 生成秒 | 読み誤り |\n|---|---|---|---|---|---|---|---|---|")
    keys = ("language", "gender", "pitch", "effort")
    for k, g in itertools.groupby(rows, key=lambda r: tuple(r[x] for x in keys)):
        g = list(g)
        mean = lambda f: st.mean(r[f] for r in g)
        err = "未測定" if g[0]["error"] is None else f"{mean('error'):.0%}"
        print(f"| {' | '.join(k)} | {mean('pitch_hz'):.0f} | {mean('effort_db'):.1f} | {mean('seconds'):.1f} | {mean('render_s'):.1f} | {err} |")
    # 指定の片方だけを変えた組を比べ、音が指定どおりの向きに動いた割合を出す
    for name, key, small, big, value in (("低い < 高い", "pitch", "low", "high", "pitch_hz"), ("男性 < 女性", "gender", "male", "female", "pitch_hz"), ("弱い < 強い", "effort", "soft", "shout", "effort_db")):
        at = {tuple(r[x] for x in (*keys, "seed")): r[value] for r in rows}
        i = keys.index(key)
        pairs = [(v, at[(*k[:i], big, *k[i + 1 :])]) for k, v in at.items() if k[i] == small]
        print(f"{name}: {sum(a < b for a, b in pairs)}/{len(pairs)}")


if __name__ == "__main__":
    main()

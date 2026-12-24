"""声の WAV を採点する。高さ・張り・音量は音から、発音は文字起こし結果から測る。"""
import re
import subprocess
import warnings
import unicodedata
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

HERE = Path(__file__).parent
SR = 16000


def load(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)  # 音以外の付加情報を読み飛ばす通知
        sr, x = wavfile.read(path)
    x = x.astype(np.float64) / (np.iinfo(x.dtype).max if x.dtype.kind == "i" else 1)
    if x.ndim > 1:
        x = x.mean(axis=1)
    g = np.gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g)


def pitch_hz(x, lo=60, hi=500):
    """有声区間の基本周波数の中央値。40ms 窓の正規化自己相関で求める。"""
    n, hop = int(0.04 * SR), int(0.01 * SR)
    loud = np.sqrt((x**2).mean()) * 0.5
    found = []
    for i in range(0, len(x) - 2 * n, hop):
        a = x[i : i + n]
        if np.sqrt((a**2).mean()) < loud:
            continue
        lags = np.arange(SR // hi, SR // lo + 1)
        b = np.lib.stride_tricks.sliding_window_view(x[i : i + n + lags[-1]], n)[lags]
        r = b @ a / (np.sqrt((b**2).sum(1) * (a**2).sum()) + 1e-12)
        if r.max() < 0.6:
            continue
        # 最大値に近い山のうち最短の周期を選び、1 オクターブ下の取り違えを防ぐ
        k = np.flatnonzero(r >= 0.9 * r.max())[0]
        while k + 1 < len(r) and r[k + 1] > r[k]:
            k += 1
        # 端の値は「範囲の外に本当の周期がある」印なので採用しない
        if 0 < k < len(r) - 1:
            found.append(SR / lags[k])
    return float(np.median(found)) if len(found) >= 5 else float("nan")


def acoustics(path):
    x = load(path)
    power = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    high, low = power[(f >= 1000) & (f < 5000)].sum(), power[(f >= 80) & (f < 1000)].sum()
    return {
        "seconds": len(x) / SR,
        "pitch_hz": pitch_hz(x),
        # 声を張るほど高い帯域が増える。再生音量を変えても動かないので「声の強さ」の目安になる
        "effort_db": float(10 * np.log10((high + 1e-12) / (low + 1e-12))),
        "level_db": float(20 * np.log10(np.sqrt((x**2).mean()) + 1e-12)),
        "clipped": float((np.abs(x) >= 0.999).mean()),
    }


def reading(text, language):
    text = unicodedata.normalize("NFKC", text)
    if language == "japanese":
        exe = HERE / ".yomi"
        src = HERE / "yomi.swift"
        if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(["swiftc", "-O", str(src), "-o", str(exe)], check=True)
        text = subprocess.run([str(exe)], input=text.replace("\n", " ") + "\n", capture_output=True, text=True, check=True).stdout
    text = unicodedata.normalize("NFD", text.lower())
    return re.sub(r"[^a-z]", "", text)


def error_rate(expected, heard, language):
    """読みの編集距離 ÷ 正解の長さ。0 が完全一致。"""
    a, b = reading(expected, language), reading(heard, language)
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1] / max(len(a), 1)

"""段階 1 の自作ドラムループ。標準ライブラリと NumPy だけを使う。

BPM と拍の格子は生成時に分かっている。ライセンスは self-made。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline.loops import write_wav
from pipeline.rights import COMMERCIAL
from pipeline.tempo import beat_grid

SAMPLE_RATE = 44100
# 80〜140 と 136 は、2027-01-01 の手元測定で librosa のテンポ誤差が 1 BPM 以内、拍の F 値が 0.90 以上だった。
# 150 と 160 は同じ合成でテンポ誤差が 1 BPM を超えた。学習には入れるが、リズムの判定には入れない。
JUDGED_BPMS = (80, 100, 120, 130, 136, 140)
TRAIN_ONLY_BPMS = (150, 160)
STYLES = ("phonk", "brazilian-funk")
BARS = 8


def _burst(length: int, freq: float, decay: float, sample_rate: int) -> np.ndarray:
    t = np.arange(length) / sample_rate
    envelope = np.exp(-t * decay)
    return (envelope * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def render_loop(bpm: float, style: str, *, bars: int = BARS, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    beat = 60.0 / bpm
    samples = int(round(bars * 4 * beat * sample_rate))
    audio = np.zeros(samples, dtype=np.float32)
    step = beat / 4.0
    total_steps = bars * 16
    for index in range(total_steps):
        start = int(round(index * step * sample_rate))
        if start >= samples:
            break
        # 拍の頭にキック。追跡が拍を取りやすいようにする。
        if index % 4 == 0:
            length = min(int(0.08 * sample_rate), samples - start)
            # 拍の頭を、追跡が 70 ms の窓で拾える短い立ち上がりにする。
            audio[start : start + length] += 0.95 * _burst(length, 60.0, 28.0, sample_rate)
            click = min(int(0.008 * sample_rate), samples - start)
            audio[start : start + click] += 0.45
        if style == "phonk" and index % 4 == 2:
            length = min(int(0.04 * sample_rate), samples - start)
            audio[start : start + length] += 0.12 * _burst(length, 1800.0, 50.0, sample_rate)
        if style == "brazilian-funk" and index % 8 in {3, 6}:
            length = min(int(0.05 * sample_rate), samples - start)
            audio[start : start + length] += 0.22 * _burst(length, 70.0, 30.0, sample_rate)
        if style == "bright-jpop" and index % 8 == 4:
            length = min(int(0.05 * sample_rate), samples - start)
            audio[start : start + length] += 0.3 * _burst(length, 400.0, 40.0, sample_rate)
        if index % 2 == 1:
            length = min(int(0.015 * sample_rate), samples - start)
            audio[start : start + length] += 0.06 * _burst(length, 6000.0, 90.0, sample_rate)
    peak = float(np.max(np.abs(audio))) or 1.0
    return (audio / peak * 0.9).astype(np.float32)


def write_stage1_loops(root: Path) -> list[dict]:
    directory = root / "commercial" / "synth"
    directory.mkdir(parents=True, exist_ok=True)
    items = []
    for style in STYLES:
        for bpm in JUDGED_BPMS + TRAIN_ONLY_BPMS:
            audio = render_loop(float(bpm), style)
            name = f"synth-{style}-{bpm}"
            path = directory / f"{name}.wav"
            write_wav(path, audio, SAMPLE_RATE)
            duration = audio.size / SAMPLE_RATE
            judged = bpm in JUDGED_BPMS
            item = {
                "id": name,
                "source_url": f"self-made:{name}",
                "license": "self-made",
                "sha256": None,
                "path": str(path.relative_to(root)),
                "split": COMMERCIAL,
                "stage": 1,
                "status": "downloaded",
                "duration_sec": duration,
                "sample_rate": SAMPLE_RATE,
                "style": style,
                "ref_bpm": float(bpm),
                "ref_beats": beat_grid(float(bpm), duration),
                "ref_source": "synthesis",
                "rhythm_judge": judged,
            }
            if not judged:
                item["label_note"] = "合成はしたが、この BPM では librosa のテンポ誤差が 1 を超えた。学習だけに使う。"
            items.append(item)
    return items

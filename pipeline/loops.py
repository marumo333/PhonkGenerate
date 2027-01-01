"""ループを 16 ステップの格子にする。音色は学習しない。"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

STEPS = 16
BANDS = 3  # 低域・中域・高域のオンセット有無


def decode_mono(path: Path, sample_rate: int = 22050) -> np.ndarray:
    """モノラルにする。wav は標準ライブラリで読み、それ以外は ffmpeg を使う。"""
    if path.suffix.lower() == ".wav":
        return _read_wav(path, sample_rate)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw = subprocess.check_output(command)
    audio = np.frombuffer(raw, dtype=np.float32)
    if audio.size == 0:
        raise ValueError(f"音声が空: {path}")
    return audio


def _read_wav(path: Path, sample_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"16bit 以外の wav は ffmpeg が必要: {path}")
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if rate != sample_rate and pcm.size:
        duration = pcm.size / rate
        target = max(1, int(round(duration * sample_rate)))
        source_x = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        target_x = np.linspace(0.0, 1.0, target, endpoint=False)
        pcm = np.interp(target_x, source_x, pcm).astype(np.float32)
    if pcm.size == 0:
        raise ValueError(f"音声が空: {path}")
    return pcm


def onset_grid(audio: np.ndarray, sample_rate: int = 22050, bars: int = 8, bpm: float | None = None) -> np.ndarray:
    """先頭から bars 小節ぶん、各ステップの帯域エネルギーが中央値を超えたかを返す。

    戻り値の形は [bars * STEPS, BANDS]。テンポ推定はせず、区間を等分する。
    BPM が分かる素材は、1 ステップを 16 分音符にする。短いループは繰り返して埋める。
    """
    total_steps = STEPS * bars
    if audio.size < total_steps:
        audio = np.pad(audio, (0, total_steps - audio.size))
    if bpm:
        window = int(round(sample_rate * bars * 4 * 60.0 / float(bpm)))
        clip = np.resize(audio, window) if audio.size < window else audio[:window]
    else:
        # BPM が分からない素材は、先頭の最大 16 秒を等分する。
        clip = audio[: min(audio.size, sample_rate * 16)]
    edges = np.linspace(0, clip.size, total_steps + 1, dtype=int)
    grid = np.zeros((total_steps, BANDS), dtype=np.float32)
    spectrums = []
    for index in range(total_steps):
        frame = clip[edges[index] : edges[index + 1]]
        if frame.size < 8:
            spectrums.append(np.zeros(BANDS, dtype=np.float32))
            continue
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(frame.size)))
        freqs = np.fft.rfftfreq(frame.size, 1.0 / sample_rate)
        bands = []
        for low, high in ((20, 150), (150, 2000), (2000, 8000)):
            mask = (freqs >= low) & (freqs < high)
            bands.append(float(spectrum[mask].mean()) if np.any(mask) else 0.0)
        spectrums.append(np.array(bands, dtype=np.float32))
    stacked = np.stack(spectrums)
    median = np.median(stacked, axis=0, keepdims=True)
    grid = (stacked > median).astype(np.float32)
    return grid


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = 22050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def make_fixture_loops(directory: Path) -> list[Path]:
    """検査用の自作ループ。学習データの代わりに、煙試験だけで使う。"""
    directory.mkdir(parents=True, exist_ok=True)
    sample_rate = 22050
    paths = []
    rng = np.random.default_rng(0)
    for index in range(4):
        seconds = 4.0
        audio = np.zeros(int(sample_rate * seconds), dtype=np.float32)
        step = int(sample_rate * seconds / (STEPS * 2))
        for step_index in range(STEPS * 2):
            if step_index % (index + 2) == 0:
                start = step_index * step
                length = min(400, audio.size - start)
                t = np.arange(length) / sample_rate
                freq = 60.0 if step_index % 4 == 0 else 1800.0
                audio[start : start + length] += (0.6 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        audio += (0.01 * rng.standard_normal(audio.size)).astype(np.float32)
        path = directory / f"fixture-{index}.wav"
        write_wav(path, audio, sample_rate)
        paths.append(path)
    return paths

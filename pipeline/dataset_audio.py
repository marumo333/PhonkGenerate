"""商用 Volume の音声から、ボコーダ用の短い区間を取る。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from pipeline.fsio import atomic_savez, atomic_write_json
from pipeline.loops import decode_mono
from pipeline.manifest import sha256_file
from pipeline.mel import HOP, N_MELS, SAMPLE_RATE, wav_to_mel

SEGMENT = 16384
FRAMES = SEGMENT // HOP
VOCODER_CHECKPOINT_EVERY = 2000
# 110,000 ステップを三段に分ける。
VOCODER_SEGMENT_SCHEDULE = ((0, 4096), (36_667, 8192), (73_334, 16384))


def vocoder_segment_for_step(step: int) -> int:
    chosen = VOCODER_SEGMENT_SCHEDULE[0][1]
    for start, segment in VOCODER_SEGMENT_SCHEDULE:
        if step >= start:
            chosen = segment
    return chosen


class VocoderSegments(Dataset):
    def __init__(self, paths: list[Path]):
        if not paths:
            raise ValueError("ボコーダの音声が無い")
        self.paths = list(paths)

    def __len__(self) -> int:
        return max(len(self.paths), 64)

    def __getitem__(self, index: int):
        path = self.paths[index % len(self.paths)]
        audio = decode_mono(path, SAMPLE_RATE)
        if audio.size < SEGMENT:
            audio = np.pad(audio, (0, SEGMENT - audio.size))
        start = 0
        if audio.size > SEGMENT:
            start = int(np.random.randint(0, audio.size - SEGMENT + 1))
        wave = audio[start : start + SEGMENT]
        mel = wav_to_mel(wave)
        if mel.shape[1] < FRAMES:
            mel = np.pad(mel, ((0, 0), (0, FRAMES - mel.shape[1])))
        mel = mel[:, :FRAMES]
        if mel.shape != (N_MELS, FRAMES):
            raise RuntimeError(f"メルの形が違う: {mel.shape}")
        return torch.from_numpy(mel), torch.from_numpy(wave).unsqueeze(0)


def cache_dir_for(work_dir: Path) -> Path:
    return work_dir / "vocoder-cache"


def segment_starts(size: int, path: Path, windows_per_file: int) -> list[int]:
    """区間の開始はメルのフレーム境界にする。歌声のレンダリングは全長を区切って使う。"""
    last = max(0, size - SEGMENT)
    if path.parent.name == "renders":
        return list(range(0, max(1, size), SEGMENT))
    starts = [(window * (last + 1) // windows_per_file) // HOP * HOP for window in range(windows_per_file)]
    return sorted(set(starts))


def precompute_vocoder_cache(work_dir: Path, paths: list[Path], *, windows_per_file: int = 4) -> Path:
    """区間とメルを Volume に先に書く。学習中の復号を減らす。入力が変われば作り直す。"""
    dest = cache_dir_for(work_dir)
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "index.json"
    inputs = [[str(path), sha256_file(path)] for path in paths]
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("inputs") == inputs:
        return dest
    marker.unlink(missing_ok=True)
    for old in dest.glob("*.npz"):
        old.unlink()
    written = []
    for file_index, path in enumerate(paths):
        audio = decode_mono(path, SAMPLE_RATE)
        if audio.size < SEGMENT:
            audio = np.pad(audio, (0, SEGMENT - audio.size))
        for window, start in enumerate(segment_starts(audio.size, path, windows_per_file)):
            wave = audio[start : start + SEGMENT].astype(np.float32)
            mel = wav_to_mel(wave).astype(np.float32)
            name = f"{file_index:05d}-{window:02d}.npz"
            if wave.size < SEGMENT:
                wave = np.pad(wave, (0, SEGMENT - wave.size))
                mel = wav_to_mel(wave).astype(np.float32)
            atomic_savez(dest / name, wave=wave, mel=mel)
            written.append(name)
    atomic_write_json(marker, {"items": written, "segment": SEGMENT, "inputs": inputs})
    return dest


class VocoderCache(Dataset):
    def __init__(self, cache_dir: Path, *, segment: int):
        self.paths = sorted(Path(cache_dir).glob("*.npz"))
        if not self.paths:
            raise ValueError("ボコーダの事前計算が無い")
        if segment > SEGMENT or SEGMENT % segment != 0:
            raise ValueError("区間長は 16384 を割り切る")
        self.segment = segment
        self.frames = segment // HOP

    def __len__(self) -> int:
        return max(len(self.paths), 64)

    def __getitem__(self, index: int):
        payload = np.load(self.paths[index % len(self.paths)])
        wave = payload["wave"]
        mel = payload["mel"]
        max_start = max(0, wave.shape[0] - self.segment)
        start = 0 if max_start == 0 else int(np.random.randint(0, max_start // HOP + 1)) * HOP
        wave = wave[start : start + self.segment]
        mel_start = start // HOP
        mel = mel[:, mel_start : mel_start + self.frames]
        if mel.shape[1] < self.frames:
            mel = np.pad(mel, ((0, 0), (0, self.frames - mel.shape[1])))
        return torch.from_numpy(mel[:, : self.frames]), torch.from_numpy(wave).unsqueeze(0)


def commercial_audio_paths(root: Path) -> list[Path]:
    """段階 1 の商用音声と、あればつくよみちゃんのレンダリング。評価用のレンダリングは入れない。"""
    paths: list[Path] = []
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("items", []):
            if item.get("status") != "downloaded" or item.get("split") != "commercial":
                continue
            rel = item.get("path")
            if not rel:
                continue
            path = root / rel
            if path.suffix.lower() in {".wav", ".mp3"} and path.exists():
                paths.append(path)
    render_root = root / "commercial" / "renders"
    if render_root.exists():
        paths.extend(sorted(render_root.glob("**/*.wav")))
    # 同じパスを二度入れない。
    unique = []
    seen = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique

"""商用 Volume の音声から、ボコーダ用の短い区間を取る。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from pipeline.loops import decode_mono
from pipeline.mel import HOP, N_MELS, SAMPLE_RATE, wav_to_mel

SEGMENT = 16384
FRAMES = SEGMENT // HOP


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


def commercial_audio_paths(root: Path) -> list[Path]:
    """段階 1 の商用音声と、あればつくよみちゃんのレンダリング。"""
    import json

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

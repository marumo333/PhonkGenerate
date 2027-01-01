"""音響モデル用の、音素・音高・長さ・メル。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class AcousticNpz(Dataset):
    def __init__(self, paths: list[Path], frames: int):
        if not paths:
            raise ValueError("音響の学習データが無い")
        self.paths = paths
        self.frames = frames

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        payload = np.load(self.paths[index])
        mel = payload["mel"]
        if mel.shape[0] < self.frames:
            mel = np.pad(mel, ((0, self.frames - mel.shape[0]), (0, 0)))
        start = 0
        if mel.shape[0] > self.frames:
            start = int(np.random.randint(0, mel.shape[0] - self.frames + 1))
        mel = mel[start : start + self.frames]
        ph = payload["ph"]
        pitch = np.clip(payload["pitch"], 0, 127)
        dur = payload["dur"]
        return (
            torch.from_numpy(ph.astype(np.int64)),
            torch.from_numpy(pitch.astype(np.int64)),
            torch.from_numpy(dur.astype(np.int64)),
            torch.from_numpy(mel.astype(np.float32)),
        )


def collate_acoustic(batch):
    max_ph = max(item[0].numel() for item in batch)
    frames = batch[0][3].shape[0]
    ph = torch.zeros(len(batch), max_ph, dtype=torch.long)
    pitch = torch.zeros(len(batch), max_ph, dtype=torch.long)
    dur = torch.ones(len(batch), max_ph, dtype=torch.long)
    mel = torch.stack([item[3] for item in batch])
    for index, (item_ph, item_pitch, item_dur, _mel) in enumerate(batch):
        length = item_ph.numel()
        ph[index, :length] = item_ph
        pitch[index, :length] = item_pitch
        # 長さの合計がフレーム数に届くよう、最後の音を伸ばす。
        scaled = item_dur.clone()
        total = int(scaled.sum())
        if total < frames:
            scaled[-1] += frames - total
        elif total > frames:
            overflow = total - frames
            scaled[-1] = max(1, int(scaled[-1]) - overflow)
        dur[index, :length] = scaled
    return ph, pitch, dur, mel

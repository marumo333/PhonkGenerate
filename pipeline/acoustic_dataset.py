"""音響モデル用の、音素・音高・長さ・メル。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from pipeline.phonemes import SILENCE_ID

MEL_FLOOR = 1e-5
PHONEME_BUCKETS = (16, 32, 64, 96, 128, 192, 256, 384, 512)


def bucket_phonemes(length: int) -> int:
    for bucket in PHONEME_BUCKETS:
        if length <= bucket:
            return bucket
    return PHONEME_BUCKETS[-1]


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
        mel = payload["mel"].astype(np.float32)
        ph, pitch, dur = crop_alignment(
            payload["ph"], np.clip(payload["pitch"], 0, 127), payload["dur"], mel.shape[0], self.frames
        )
        start = crop_alignment.start
        mel = mel[start : start + self.frames]
        if mel.shape[0] < self.frames:
            # 足りないぶんは無音で埋める。対数メルの 0 は大きな音になる。
            mel = np.pad(mel, ((0, self.frames - mel.shape[0]), (0, 0)), constant_values=np.log(MEL_FLOOR))
        return (
            torch.from_numpy(ph),
            torch.from_numpy(pitch),
            torch.from_numpy(dur),
            torch.from_numpy(mel),
        )


def crop_alignment(ph, pitch, dur, mel_frames: int, frames: int):
    """メルと同じ区間の音素、音高、長さを返す。長さの合計は frames になる。

    切り出しの開始フレームは crop_alignment.start に置く。
    """
    start = 0
    if mel_frames > frames:
        start = int(np.random.randint(0, mel_frames - frames + 1))
    crop_alignment.start = start
    owner = np.repeat(np.arange(len(dur)), dur)[: max(0, mel_frames)]
    window = owner[start : start + frames]
    if window.size < frames:
        window = np.concatenate([window, np.full(frames - window.size, -1, dtype=window.dtype)])
    edges = np.flatnonzero(np.diff(window)) + 1
    starts = np.concatenate([[0], edges])
    lengths = np.diff(np.concatenate([starts, [window.size]]))
    notes = window[starts]
    out_ph = np.where(notes < 0, SILENCE_ID, np.asarray(ph)[notes]).astype(np.int64)
    out_pitch = np.where(notes < 0, 0, np.asarray(pitch)[notes]).astype(np.int64)
    return out_ph, out_pitch, lengths.astype(np.int64)


def collate_acoustic(batch):
    max_ph = max(item[0].numel() for item in batch)
    bucket = bucket_phonemes(max_ph)
    ph = torch.zeros(len(batch), bucket, dtype=torch.long)
    pitch = torch.zeros(len(batch), bucket, dtype=torch.long)
    dur = torch.zeros(len(batch), bucket, dtype=torch.long)
    mel = torch.stack([item[3] for item in batch])
    for index, (item_ph, item_pitch, item_dur, _mel) in enumerate(batch):
        length = min(item_ph.numel(), bucket)
        ph[index, :length] = item_ph[:length]
        pitch[index, :length] = item_pitch[:length]
        dur[index, :length] = item_dur[:length]
    return ph, pitch, dur, mel

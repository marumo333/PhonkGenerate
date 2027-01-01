"""44.1 kHz、128 ビン、hop 512 のメル。ボコーダと音響モデルで同じ設定を使う。"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 44100
N_MELS = 128
HOP = 512
N_FFT = 2048
FMIN = 0.0
FMAX = 22050.0


def wav_to_mel(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    if sample_rate != SAMPLE_RATE:
        raise ValueError("メルは 44.1 kHz だけ")
    import librosa

    mel = librosa.feature.melspectrogram(
        y=np.asarray(audio, dtype=np.float32),
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=1.0,
    )
    return np.log(np.clip(mel, 1e-5, None)).astype(np.float32)

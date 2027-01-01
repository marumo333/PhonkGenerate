"""44.1 kHz、128 ビン、hop 512 のメル。ボコーダと音響モデルで同じ設定を使う。"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 44100
N_MELS = 128
HOP = 512
N_FFT = 2048
FMIN = 0.0
FMAX = 22050.0


_MEL_BASIS = None
_WINDOW = None


def torch_logmel(wave):
    """学習用のメル。設定は wav_to_mel と同じ。勾配を通す。"""
    global _MEL_BASIS, _WINDOW
    import torch

    if wave.dim() == 3:
        wave = wave.squeeze(1)
    device = wave.device
    if _MEL_BASIS is None or _MEL_BASIS.device != device:
        import librosa

        basis = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
        _MEL_BASIS = torch.tensor(basis, dtype=torch.float32, device=device)
        _WINDOW = torch.hann_window(N_FFT, device=device)
    spec = torch.stft(
        wave.float(),
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=_WINDOW,
        center=True,
        return_complex=True,
    )
    mag = spec.abs()
    mel = torch.matmul(_MEL_BASIS, mag)
    return torch.log(torch.clamp(mel, min=1e-5))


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

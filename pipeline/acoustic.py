"""歌唱の音響モデル。試行で使った仮の回帰モデルと同じ幅・層数。内部構造の最終決定ではない。"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

N_MELS = 128


class SinusoidalPE(nn.Module):
    def __init__(self, d: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class Encoder(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, ffn: int):
        super().__init__()
        self.ph_emb = nn.Embedding(200, d)
        self.pitch_emb = nn.Embedding(128, d)
        self.dur_proj = nn.Linear(1, d)
        self.pe = SinusoidalPE(d)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.dur_pred = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, 1, 3, padding=1))
        self.pitch_pred = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, 1, 3, padding=1))

    def forward(self, ph, pitch, dur):
        x = self.ph_emb(ph) + self.pitch_emb(pitch) + self.dur_proj(dur.unsqueeze(-1).float())
        x = self.enc(self.pe(x))
        dur_hat = self.dur_pred(x.transpose(1, 2)).squeeze(1)
        pitch_hat = self.pitch_pred(x.transpose(1, 2)).squeeze(1)
        return x, dur_hat, pitch_hat


def length_regulate_loop(x: torch.Tensor, dur: torch.Tensor, max_frames: int) -> torch.Tensor:
    """以前のバッチごとの実装。一致の試験にだけ残す。"""
    outs = []
    for batch in range(x.size(0)):
        y = torch.repeat_interleave(x[batch], dur[batch], dim=0)
        if y.size(0) < max_frames:
            y = F.pad(y, (0, 0, 0, max_frames - y.size(0)))
        outs.append(y[:max_frames])
    return torch.stack(outs)


def length_regulate(x: torch.Tensor, dur: torch.Tensor, max_frames: int) -> torch.Tensor:
    """長さで伸ばす。バッチをまたいで一度に集め、CUDA graph の形を固定しやすくする。"""
    ends = torch.cumsum(dur.clamp(min=0), dim=1)
    positions = torch.arange(max_frames, device=x.device)
    index = torch.searchsorted(ends.contiguous(), positions.unsqueeze(0).expand(x.size(0), -1).contiguous(), right=True)
    index = index.clamp(max=x.size(1) - 1)
    gathered = x.gather(1, index.unsqueeze(-1).expand(-1, -1, x.size(2)))
    valid = positions.unsqueeze(0) < ends[:, -1:]
    return gathered * valid.unsqueeze(-1).to(dtype=gathered.dtype)


class RegressionAcoustic(nn.Module):
    """音素 + MIDI 音高 + 長さ → メル。試行の仮モデルと同じ構成。"""

    def __init__(self, d: int = 512, enc_layers: int = 6, dec_layers: int = 8, heads: int = 8, ffn: int = 2048):
        super().__init__()
        self.encoder = Encoder(d, enc_layers, heads, ffn)
        self.pe = SinusoidalPE(d)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerEncoder(layer, dec_layers, enable_nested_tensor=False)
        self.postnet = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2),
            nn.Tanh(),
            nn.Conv1d(d, d, 5, padding=2),
            nn.Tanh(),
            nn.Conv1d(d, N_MELS, 5, padding=2),
        )
        self.mel_out = nn.Linear(d, N_MELS)

    def forward(self, ph, pitch, dur, frames: int):
        x, dur_hat, pitch_hat = self.encoder(ph, pitch, dur)
        y = self.pe(length_regulate(x, dur, frames))
        y = self.dec(y)
        mel = self.mel_out(y) + self.postnet(y.transpose(1, 2)).transpose(1, 2)
        return mel, dur_hat, pitch_hat


def count_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())

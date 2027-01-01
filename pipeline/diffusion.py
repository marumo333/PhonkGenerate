"""浅い拡散の音響モデル。補助デコーダが下書きを出し、拡散が数ステップだけ直す。

幅と層数は試行の DiffSinger 型に合わせる。k と復号ステップは文書が TBD なので、
実装の既定だけを置く。合格線ではない。
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.acoustic import Encoder, RegressionAcoustic, SinusoidalPE, count_params, length_regulate

N_MELS = 128
# 文書の k とステップ数は TBD。学習を回すための実装既定。
DEFAULT_SHALLOW_K = 40
DEFAULT_DENOISE_STEPS = 4
DIFFUSION_STEPS = 100


class ShallowDiffusionAcoustic(nn.Module):
    def __init__(self, d: int = 512, enc_layers: int = 6, dec_layers: int = 9, heads: int = 8, ffn: int = 2048):
        super().__init__()
        self.draft = RegressionAcoustic(d=d, enc_layers=enc_layers, dec_layers=8, heads=heads, ffn=ffn)
        self.pe = SinusoidalPE(d)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=0.1, batch_first=True, norm_first=True)
        self.denoiser = nn.TransformerEncoder(layer, dec_layers, enable_nested_tensor=False)
        self.mel_in = nn.Linear(N_MELS, d)
        self.step_emb = nn.Embedding(DIFFUSION_STEPS + 1, d)
        self.mel_out = nn.Linear(d, N_MELS)
        betas = torch.linspace(1e-4, 0.02, DIFFUSION_STEPS)
        alphas = 1.0 - betas
        self.register_buffer("alpha_bar", torch.cumprod(alphas, dim=0), persistent=False)

    def draft_mel(self, ph, pitch, dur, frames: int):
        return self.draft(ph, pitch, dur, frames)

    def denoise(self, noisy: torch.Tensor, cond: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        hidden = self.mel_in(noisy) + cond + self.step_emb(step).unsqueeze(1)
        hidden = self.denoiser(self.pe(hidden))
        return self.mel_out(hidden)

    def condition(self, ph, pitch, dur, frames: int) -> torch.Tensor:
        encoded, _, _ = self.draft.encoder(ph, pitch, dur)
        return self.pe(length_regulate(encoded, dur, frames))

    def forward(self, ph, pitch, dur, mel, frames: int):
        draft, dur_hat, pitch_hat = self.draft_mel(ph, pitch, dur, frames)
        step = torch.randint(1, DIFFUSION_STEPS, (mel.size(0),), device=mel.device)
        noise = torch.randn_like(mel)
        alpha = self.alpha_bar[step - 1].view(-1, 1, 1)
        noisy = alpha.sqrt() * mel + (1.0 - alpha).sqrt() * noise
        pred_noise = self.denoise(noisy, self.condition(ph, pitch, dur, frames), step)
        return draft, pred_noise, noise, dur_hat, pitch_hat

    @torch.no_grad()
    def sample(self, ph, pitch, dur, frames: int, shallow_k: int = DEFAULT_SHALLOW_K, steps: int = DEFAULT_DENOISE_STEPS):
        draft, _, _ = self.draft_mel(ph, pitch, dur, frames)
        cond = self.condition(ph, pitch, dur, frames)
        step_index = max(1, min(DIFFUSION_STEPS - 1, shallow_k))
        alpha = self.alpha_bar[step_index - 1]
        current = alpha.sqrt() * draft + (1.0 - alpha).sqrt() * torch.randn_like(draft)
        # DDIM（eta = 0）。予測した雑音から元のメルを戻し、次の段の雑音の量で混ぜ直す。
        schedule = torch.unique_consecutive(torch.linspace(step_index, 1, steps, device=draft.device).long()).tolist()
        for position, step in enumerate(schedule):
            step_batch = torch.full((draft.size(0),), int(step), device=draft.device, dtype=torch.long)
            pred = self.denoise(current, cond, step_batch)
            now = self.alpha_bar[int(step) - 1]
            clean = (current - (1.0 - now).sqrt() * pred) / now.sqrt()
            following = self.alpha_bar[int(schedule[position + 1]) - 1] if position + 1 < len(schedule) else now.new_tensor(1.0)
            current = following.sqrt() * clean + (1.0 - following).sqrt() * pred
        return current


def diffusion_loss(model: ShallowDiffusionAcoustic, batch) -> torch.Tensor:
    ph, pitch, dur, mel = batch
    draft, pred_noise, noise, dur_hat, pitch_hat = model(ph, pitch, dur, mel, mel.size(1))
    return (
        F.l1_loss(draft, mel)
        + F.mse_loss(pred_noise, noise)
        + 0.1 * F.mse_loss(dur_hat, dur.float())
        + 0.1 * F.mse_loss(pitch_hat, pitch.float())
    )


def production_param_count() -> int:
    return count_params(ShallowDiffusionAcoustic())

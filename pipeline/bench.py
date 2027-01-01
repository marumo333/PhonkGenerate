"""A100 の秒/ステップ。費用は steps × s/step ÷ 3600 × 2.411。"""
from __future__ import annotations

import time

import torch
from torch.nn import functional as F

from pipeline.cost import CAP_USD, cost_usd
from pipeline.diffusion import ShallowDiffusionAcoustic, diffusion_loss
from pipeline.train_acoustic import synthetic_batch
from pipeline.vocoder import BigVGANBase44k, MultiPeriodDiscriminator

# 試行と同じ本番の大きさ。音響はバッチ 48、8 秒。ボコーダはバッチ 16、16384 サンプル。
ACOUSTIC_BATCH = 48
ACOUSTIC_FRAMES = 689
ACOUSTIC_PHONEMES = 96
VOCODER_BATCH = 16
VOCODER_SAMPLES = 16384
VOCODER_FRAMES = VOCODER_SAMPLES // 512
PROJECT_ACOUSTIC_STEPS = (200_000, 500_000)
PROJECT_VOCODER_STEPS = 110_000


def project_cost(*, sec_per_step: float, steps: int) -> dict:
    cost = cost_usd(steps, sec_per_step)
    return {
        "steps": steps,
        "sec_per_step": sec_per_step,
        "cost_usd": cost,
        "cap_usd": CAP_USD,
        "fits_cap": cost <= CAP_USD,
        "formula": "steps * sec_per_step / 3600 * 2.411",
    }


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_acoustic(*, warmup: int = 3, steps: int = 12, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ShallowDiffusionAcoustic().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    for _ in range(warmup):
        batch = synthetic_batch(ACOUSTIC_BATCH, ACOUSTIC_FRAMES, ACOUSTIC_PHONEMES, device)
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion_loss(model, batch)
        loss.backward()
        optimizer.step()
    _sync()
    began = time.perf_counter()
    for _ in range(steps):
        batch = synthetic_batch(ACOUSTIC_BATCH, ACOUSTIC_FRAMES, ACOUSTIC_PHONEMES, device)
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion_loss(model, batch)
        loss.backward()
        optimizer.step()
    _sync()
    sec = (time.perf_counter() - began) / max(1, steps)
    params = sum(parameter.numel() for parameter in model.parameters())
    return {
        "model": "shallow-diffusion",
        "params": params,
        "batch": ACOUSTIC_BATCH,
        "frames": ACOUSTIC_FRAMES,
        "device": device,
        "sec_per_step": sec,
        "steps_timed": steps,
        "projections": [project_cost(sec_per_step=sec, steps=count) for count in PROJECT_ACOUSTIC_STEPS],
    }


def bench_vocoder(*, warmup: int = 3, steps: int = 12, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    generator = BigVGANBase44k().to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    opt_g = torch.optim.AdamW(generator.parameters(), lr=1e-4, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=1e-4, betas=(0.8, 0.99))
    mel = torch.randn(VOCODER_BATCH, 128, VOCODER_FRAMES, device=device)
    wave = torch.randn(VOCODER_BATCH, 1, VOCODER_SAMPLES, device=device)
    generator.train()
    discriminator.train()

    def one_step() -> None:
        fake = generator(mel)[..., :VOCODER_SAMPLES]
        opt_d.zero_grad(set_to_none=True)
        real_scores = discriminator(wave)
        fake_scores = discriminator(fake.detach())
        loss_d = sum(torch.mean((score - 1) ** 2) for score in real_scores) + sum(
            torch.mean(score**2) for score in fake_scores
        )
        loss_d.backward()
        opt_d.step()
        opt_g.zero_grad(set_to_none=True)
        fake_scores = discriminator(fake)
        loss_g = sum(torch.mean((score - 1) ** 2) for score in fake_scores) + 45.0 * F.l1_loss(fake, wave)
        loss_g.backward()
        opt_g.step()

    for _ in range(warmup):
        one_step()
    _sync()
    began = time.perf_counter()
    for _ in range(steps):
        one_step()
    _sync()
    sec = (time.perf_counter() - began) / max(1, steps)
    params = sum(parameter.numel() for parameter in generator.parameters())
    projection = project_cost(sec_per_step=sec, steps=PROJECT_VOCODER_STEPS)
    return {
        "model": "bigvgan-base-44k",
        "params": params,
        "batch": VOCODER_BATCH,
        "samples": VOCODER_SAMPLES,
        "device": device,
        "sec_per_step": sec,
        "steps_timed": steps,
        "projection": projection,
    }


def bench_a100(*, warmup: int = 3, steps: int = 12) -> dict:
    acoustic = bench_acoustic(warmup=warmup, steps=steps)
    vocoder = bench_vocoder(warmup=warmup, steps=steps)
    acoustic_500k = acoustic["projections"][1]["cost_usd"]
    combined = acoustic_500k + vocoder["projection"]["cost_usd"]
    return {
        "acoustic": acoustic,
        "vocoder": vocoder,
        "combined_500k_plus_110k_usd": combined,
        "combined_fits_cap": combined <= CAP_USD,
        "cap_usd": CAP_USD,
    }

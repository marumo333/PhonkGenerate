"""GPU ごとの温まった秒/ステップ。費用は Modal の秒単価に CPU とメモリを足す。"""
from __future__ import annotations

import time

import torch
from torch.nn import functional as F

from pipeline.accel import autocast_bf16, enable_cuda_math, make_adamw
from pipeline.acoustic_phases import diffusion_only_loss, draft_loss, freeze_draft
from pipeline.bench import ACOUSTIC_BATCH, ACOUSTIC_FRAMES, ACOUSTIC_PHONEMES, VOCODER_BATCH, _loader, _sync, _to_device
from pipeline.compile_cache import enable_compile_cache
from pipeline.cost import GPU_MEMORY_GIB, gpu_hour_rate, pick_gpu
from pipeline.diffusion import ShallowDiffusionAcoustic
from pipeline.gpu_config import save_gpu_choice
from pipeline.vocoder import BigVGANBase44k, MultiPeriodDiscriminator

BENCH_SECONDS = 360
WARMUP = 5
ACOUSTIC_STEPS_PROJECT = 500_000
VOCODER_STEPS_PROJECT = 110_000


def _peak_gib() -> float | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_reserved() / (1024**3)


def _time_loss(model, optimizer, device: str, loss_fn, *, budget_sec: float) -> dict:
    loader = _loader(10_000, 1)
    iterator = iter(loader)
    model.train()
    for _ in range(WARMUP):
        batch = _to_device(next(iterator), device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16(device == "cuda"):
            loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
    _sync()
    began = time.perf_counter()
    steps = 0
    while time.perf_counter() - began < budget_sec:
        batch = _to_device(next(iterator), device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16(device == "cuda"):
            loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
        steps += 1
    _sync()
    elapsed = time.perf_counter() - began
    return {"sec_per_step": elapsed / max(1, steps), "steps_timed": steps, "timed_sec": elapsed}


def _time_vocoder(device: str, *, budget_sec: float) -> dict:
    generator = BigVGANBase44k().to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    opt_g = make_adamw(generator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    opt_d = make_adamw(discriminator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    if device == "cuda":
        generator = torch.compile(generator, mode="reduce-overhead")
        discriminator = torch.compile(discriminator, mode="reduce-overhead")
    mel = torch.randn(VOCODER_BATCH, 128, 32, device=device)
    wave = torch.randn(VOCODER_BATCH, 1, 16384, device=device)

    def one_step() -> None:
        fake = generator(mel)[..., :16384]
        opt_d.zero_grad(set_to_none=True)
        real_scores = discriminator(wave)
        fake_scores = discriminator(fake.detach())
        loss_d = sum(torch.mean((score - 1) ** 2) for score in real_scores) + sum(torch.mean(score**2) for score in fake_scores)
        loss_d.backward()
        opt_d.step()
        opt_g.zero_grad(set_to_none=True)
        fake_scores = discriminator(fake)
        loss_g = sum(torch.mean((score - 1) ** 2) for score in fake_scores) + 45.0 * F.l1_loss(fake, wave)
        loss_g.backward()
        opt_g.step()

    for _ in range(3):
        one_step()
    _sync()
    began = time.perf_counter()
    steps = 0
    while time.perf_counter() - began < budget_sec:
        one_step()
        steps += 1
    _sync()
    elapsed = time.perf_counter() - began
    return {"sec_per_step": elapsed / max(1, steps), "steps_timed": steps, "timed_sec": elapsed}


def bench_one_gpu(gpu_name: str, root=None) -> dict:
    if root is not None:
        enable_compile_cache(root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enable_cuda_math()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    # 6 分を、下書き、拡散、ボコーダに分ける。コンパイルは計測の前。
    draft_model = ShallowDiffusionAcoustic().to(device)
    if device == "cuda":
        draft_model = torch.compile(draft_model, mode="reduce-overhead")
    draft_opt = make_adamw(draft_model.parameters(), lr=1e-4, fused=device == "cuda")
    draft = _time_loss(draft_model, draft_opt, device, draft_loss, budget_sec=BENCH_SECONDS / 3.0)
    diff_model = ShallowDiffusionAcoustic().to(device)
    freeze_draft(diff_model)
    if device == "cuda":
        diff_model = torch.compile(diff_model, mode="reduce-overhead")
    diff_opt = make_adamw((p for p in diff_model.parameters() if p.requires_grad), lr=1e-4, fused=device == "cuda")
    diffusion = _time_loss(diff_model, diff_opt, device, diffusion_only_loss, budget_sec=BENCH_SECONDS / 3.0)
    vocoder = _time_vocoder(device, budget_sec=BENCH_SECONDS / 3.0)
    peak = _peak_gib()
    memory = GPU_MEMORY_GIB[gpu_name]
    fits = peak is None or peak <= memory * 0.95
    rate = gpu_hour_rate(gpu_name)
    acoustic_sec = (draft["sec_per_step"] + diffusion["sec_per_step"]) / 2.0
    return {
        "gpu": gpu_name,
        "device": device,
        "batch_acoustic": ACOUSTIC_BATCH,
        "frames": ACOUSTIC_FRAMES,
        "phonemes": ACOUSTIC_PHONEMES,
        "draft": draft,
        "diffusion": diffusion,
        "vocoder": vocoder,
        "acoustic_sec_per_step": acoustic_sec,
        "peak_memory_gib": peak,
        "memory_gib": memory,
        "fits_memory": fits,
        "rate_usd_per_hour": rate,
        "usd_per_acoustic_500k": ACOUSTIC_STEPS_PROJECT * acoustic_sec / 3600.0 * rate,
        "usd_per_vocoder_110k": VOCODER_STEPS_PROJECT * vocoder["sec_per_step"] / 3600.0 * rate,
        "wall_sec": time.perf_counter() - began,
        "compile": "reduce-overhead",
        "bf16": device == "cuda",
    }


def write_gpu_bench(root, rows: list[dict]) -> dict:
    chosen = pick_gpu(rows)
    report = {
        "rows": rows,
        "chosen": chosen,
        "formula": "steps * sec_per_step / 3600 * (gpu_usd_per_sec + cpu + memory) * 3600",
    }
    dest = root / "production" / "bench-gpus.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    import json

    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_gpu_choice(root, chosen["gpu"], {"source": "bench-gpus", "usd": chosen})
    return report

"""A100 の秒/ステップ。費用は steps × s/step ÷ 3600 × 2.411。

コンパイル時間は秒/ステップに入れない。温まったステップだけを測る。
"""
from __future__ import annotations

import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from pipeline.accel import apply_channels_last_conv, autocast_bf16, enable_cuda_math, make_adamw
from pipeline.cost import CAP_USD, cost_usd
from pipeline.diffusion import ShallowDiffusionAcoustic, diffusion_loss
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
# 利用者が 880c1b3 で測ったボコーダ。費用の投影はこの値を使う。
VOCODER_MEASURED_SEC = 0.1625
VOCODER_MEASURED_COST_USD = 11.97
WARMUP_STEPS = 5
TIMED_STEPS = 30
SANITY_STEPS = 200
TRIAL_STANDIN_SEC = 0.1188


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


def combined_projection(*, acoustic_sec_per_step: float, acoustic_steps: int) -> dict:
    acoustic = project_cost(sec_per_step=acoustic_sec_per_step, steps=acoustic_steps)
    combined = acoustic["cost_usd"] + VOCODER_MEASURED_COST_USD
    return {
        "acoustic": acoustic,
        "vocoder_sec_per_step": VOCODER_MEASURED_SEC,
        "vocoder_steps": PROJECT_VOCODER_STEPS,
        "vocoder_cost_usd": VOCODER_MEASURED_COST_USD,
        "combined_usd": combined,
        "cap_usd": CAP_USD,
        "fits_cap": combined <= CAP_USD,
    }


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _PinnedBatch(Dataset):
    """固定の合成バッチ。ホスト側は pinned memory に置く。"""

    def __init__(self, batch: int, frames: int, n_ph: int, count: int, seed: int):
        generator = torch.Generator().manual_seed(seed)
        self.rows = []
        for _ in range(count):
            ph = torch.randint(1, 200, (batch, n_ph), generator=generator)
            pitch = torch.randint(48, 84, (batch, n_ph), generator=generator)
            dur = torch.full((batch, n_ph), frames // n_ph, dtype=torch.long)
            dur[:, : frames % n_ph] += 1
            mel = torch.randn(batch, frames, 128, generator=generator)
            if torch.cuda.is_available():
                ph, pitch, dur, mel = (tensor.pin_memory() for tensor in (ph, pitch, dur, mel))
            self.rows.append((ph, pitch, dur, mel))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        return self.rows[index]


def _loader(count: int, seed: int) -> DataLoader:
    dataset = _PinnedBatch(ACOUSTIC_BATCH, ACOUSTIC_FRAMES, ACOUSTIC_PHONEMES, count, seed)
    return DataLoader(dataset, batch_size=None, pin_memory=torch.cuda.is_available())


def _to_device(batch, device: str):
    return tuple(tensor.to(device, non_blocking=device == "cuda") for tensor in batch)


def _peak_memory() -> dict | None:
    if not torch.cuda.is_available():
        return None
    return {
        "allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
    }


def _train_step(model, optimizer, batch, *, bf16: bool) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    with autocast_bf16(bf16):
        loss = diffusion_loss(model, batch)
    loss.backward()
    optimizer.step()
    return loss.detach()


def _time_steps(model, optimizer, device: str, *, bf16: bool, warmup: int, steps: int, seed: int) -> float:
    loader = _loader(warmup + steps, seed)
    iterator = iter(loader)
    model.train()
    for _ in range(warmup):
        _train_step(model, optimizer, _to_device(next(iterator), device), bf16=bf16)
    _sync()
    began = time.perf_counter()
    for _ in range(steps):
        _train_step(model, optimizer, _to_device(next(iterator), device), bf16=bf16)
    _sync()
    return (time.perf_counter() - began) / max(1, steps)


def _profile_steps(model, optimizer, device: str, *, bf16: bool) -> list[dict]:
    """数ステップの内訳。秒/ステップの本番計測とは分ける。"""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    loader = _loader(6, 7)
    iterator = iter(loader)
    model.train()
    _train_step(model, optimizer, _to_device(next(iterator), device), bf16=bf16)
    _sync()
    with torch.profiler.profile(activities=activities) as prof:
        for _ in range(5):
            _train_step(model, optimizer, _to_device(next(iterator), device), bf16=bf16)
        _sync()
    rows = []
    sort = "cuda_time_total" if device == "cuda" else "cpu_time_total"
    for event in prof.key_averages():
        rows.append(
            {
                "name": event.key,
                "cpu_ms": event.cpu_time_total / 1000.0,
                "cuda_ms": getattr(event, "cuda_time_total", 0.0) / 1000.0,
            }
        )
    rows.sort(key=lambda row: row["cuda_ms"] if device == "cuda" else row["cpu_ms"], reverse=True)
    return rows[:12]


def _sanity_curves(device: str) -> dict:
    """同じ固定バッチで、fp32 と bf16 の損失が数百ステップ追従するかを見る。"""
    torch.manual_seed(0)
    batch_cpu = next(iter(_loader(1, 0)))
    curves = {}
    for name, bf16 in (("fp32", False), ("bf16", True)):
        torch.manual_seed(0)
        model = ShallowDiffusionAcoustic().to(device)
        optimizer = make_adamw(model.parameters(), lr=1e-4, fused=bf16)
        model.train()
        losses = []
        batch = _to_device(batch_cpu, device)
        for _ in range(SANITY_STEPS):
            loss = _train_step(model, optimizer, batch, bf16=bf16)
            losses.append(float(loss.float().cpu()))
        curves[name] = losses
    gaps = [abs(a - b) for a, b in zip(curves["fp32"], curves["bf16"], strict=True)]
    return {
        "steps": SANITY_STEPS,
        "fp32_first": curves["fp32"][0],
        "fp32_last": curves["fp32"][-1],
        "bf16_first": curves["bf16"][0],
        "bf16_last": curves["bf16"][-1],
        "max_abs_gap": max(gaps),
        "fp32": curves["fp32"],
        "bf16": curves["bf16"],
    }


def _compile_and_time(device: str, mode: str) -> dict:
    model = ShallowDiffusionAcoustic().to(device)
    apply_channels_last_conv(model)
    optimizer = make_adamw(model.parameters(), lr=1e-4, fused=True)
    compiled = torch.compile(model, mode=mode)
    # コンパイルはウォームアップに含め、計測には入れない。
    began = time.perf_counter()
    sec = _time_steps(compiled, optimizer, device, bf16=True, warmup=WARMUP_STEPS, steps=TIMED_STEPS, seed=1)
    compile_and_warm = time.perf_counter() - began
    return {
        "mode": mode,
        "sec_per_step": sec,
        "compile_and_warmup_sec": compile_and_warm,
        "peak_memory": _peak_memory(),
    }


def bench_acoustic(*, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    math = enable_cuda_math()
    fp32_model = ShallowDiffusionAcoustic().to(device)
    fp32_opt = make_adamw(fp32_model.parameters(), lr=1e-4, fused=False)
    fp32_sec = _time_steps(
        fp32_model, fp32_opt, device, bf16=False, warmup=WARMUP_STEPS, steps=TIMED_STEPS, seed=1
    )
    fp32_peak = _peak_memory()
    profile = _profile_steps(fp32_model, fp32_opt, device, bf16=False)
    optimized = []
    if device == "cuda":
        for mode in ("max-autotune", "reduce-overhead"):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                optimized.append(_compile_and_time(device, mode))
            except Exception as error:
                optimized.append({"mode": mode, "error": f"{type(error).__name__}: {error}"})
    timed = [row for row in optimized if "sec_per_step" in row]
    best = min(timed, key=lambda row: row["sec_per_step"]) if timed else None
    chosen_sec = best["sec_per_step"] if best else fp32_sec
    params = sum(parameter.numel() for parameter in ShallowDiffusionAcoustic().parameters())
    sanity = _sanity_curves(device) if device == "cuda" else {"skipped": "CUDA が無い"}
    return {
        "model": "shallow-diffusion",
        "params": params,
        "batch": ACOUSTIC_BATCH,
        "frames": ACOUSTIC_FRAMES,
        "device": device,
        "warmup": WARMUP_STEPS,
        "steps_timed": TIMED_STEPS,
        "fp32_sec_per_step": fp32_sec,
        "fp32_peak_memory": fp32_peak,
        "optimized": optimized,
        "chosen": best,
        "sec_per_step": chosen_sec,
        "math": math,
        "profile_fp32": profile,
        "trial_standin_sec_per_step": TRIAL_STANDIN_SEC,
        "gap_vs_trial": chosen_sec / TRIAL_STANDIN_SEC,
        "sanity": sanity,
        "projections": [
            combined_projection(acoustic_sec_per_step=chosen_sec, acoustic_steps=count)
            for count in PROJECT_ACOUSTIC_STEPS
        ],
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
    return {
        "model": "bigvgan-base-44k",
        "params": params,
        "batch": VOCODER_BATCH,
        "samples": VOCODER_SAMPLES,
        "device": device,
        "sec_per_step": sec,
        "steps_timed": steps,
        "projection_uses_measured_sec": VOCODER_MEASURED_SEC,
        "projection_cost_usd": VOCODER_MEASURED_COST_USD,
    }


def bench_a100() -> dict:
    acoustic = bench_acoustic()
    vocoder = bench_vocoder()
    projection = combined_projection(acoustic_sec_per_step=acoustic["sec_per_step"], acoustic_steps=500_000)
    return {
        "acoustic": acoustic,
        "vocoder": vocoder,
        "combined_500k_plus_110k_usd": projection["combined_usd"],
        "combined_fits_cap": projection["fits_cap"],
        "vocoder_cost_usd_for_cap": VOCODER_MEASURED_COST_USD,
        "cap_usd": CAP_USD,
    }

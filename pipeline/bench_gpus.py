"""GPU ごとの温まった秒/ステップ。費用は Modal の秒単価に CPU とメモリを足す。

以前は本番形のバッチを 10000 本作って pin しており、メルだけで約 158 GiB になった。
コンテナのメモリ 16 GiB を超え、900 秒の制限まで進まなかった。
"""
from __future__ import annotations

import time

import torch
from torch.nn import functional as F

from pipeline.accel import autocast_bf16, enable_cuda_math, make_adamw
from pipeline.acoustic_phases import diffusion_only_loss, draft_loss, freeze_draft
from pipeline.bench import ACOUSTIC_BATCH, ACOUSTIC_FRAMES, ACOUSTIC_PHONEMES, VOCODER_BATCH, _sync
from pipeline.compile_cache import enable_compile_cache
from pipeline.compile_step import COMPILE_MODE, mark_step_begin, maybe_compile
from pipeline.cost import GPU_MEMORY_GIB, gpu_hour_rate, pick_gpu
from pipeline.diffusion import ShallowDiffusionAcoustic
from pipeline.gpu_config import save_gpu_choice
from pipeline.vocoder import BigVGANBase44k, MultiPeriodDiscriminator

WARMUP_STEPS = 5
TIMED_STEPS = 30
ACOUSTIC_STEPS_PROJECT = 500_000
VOCODER_STEPS_PROJECT = 110_000
# 1 GPU あたりの上限の目安。超えても測定は残し、報告に書く。
PER_GPU_USD_CAP = 0.5


def progress(gpu_name: str, message: str) -> None:
    print(f"[bench-gpus {gpu_name}] {message}", flush=True)


def estimate_bench_cost_usd(*, wall_sec: float, rate_usd_per_hour: float) -> float:
    return float(wall_sec) / 3600.0 * float(rate_usd_per_hour)


def _peak_gib() -> float | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_reserved() / (1024**3)


def _fixed_acoustic_batch(device: str):
    generator = torch.Generator().manual_seed(1)
    ph = torch.randint(1, 200, (ACOUSTIC_BATCH, ACOUSTIC_PHONEMES), generator=generator)
    pitch = torch.randint(48, 84, (ACOUSTIC_BATCH, ACOUSTIC_PHONEMES), generator=generator)
    dur = torch.full((ACOUSTIC_BATCH, ACOUSTIC_PHONEMES), ACOUSTIC_FRAMES // ACOUSTIC_PHONEMES, dtype=torch.long)
    dur[:, : ACOUSTIC_FRAMES % ACOUSTIC_PHONEMES] += 1
    mel = torch.randn(ACOUSTIC_BATCH, ACOUSTIC_FRAMES, 128, generator=generator)
    if device == "cuda":
        ph, pitch, dur, mel = (tensor.pin_memory() for tensor in (ph, pitch, dur, mel))
    return tuple(tensor.to(device, non_blocking=device == "cuda") for tensor in (ph, pitch, dur, mel))


def _compile_model(model, gpu_name: str, label: str, device: str):
    if device != "cuda":
        return model
    progress(gpu_name, f"{label} compile start")
    began = time.perf_counter()
    compiled = maybe_compile(model, enabled=True)
    progress(gpu_name, f"{label} compile wrapped in {time.perf_counter() - began:.1f}s")
    return compiled


def _time_loss(model, optimizer, device: str, loss_fn, batch, *, gpu_name: str, label: str) -> dict:
    model.train()
    progress(gpu_name, f"{label} warmup start")
    compile_began = time.perf_counter()
    for step in range(WARMUP_STEPS):
        mark_step_begin()
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16(device == "cuda"):
            loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
        if step == 0:
            _sync()
            progress(gpu_name, f"{label} compile end {time.perf_counter() - compile_began:.1f}s")
    _sync()
    progress(gpu_name, f"{label} warmup end")
    progress(gpu_name, f"{label} timed steps start cap={TIMED_STEPS}")
    began = time.perf_counter()
    for _ in range(TIMED_STEPS):
        mark_step_begin()
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16(device == "cuda"):
            loss = loss_fn(model, batch)
        loss.backward()
        optimizer.step()
    _sync()
    elapsed = time.perf_counter() - began
    progress(gpu_name, f"{label} timed steps end {elapsed:.1f}s")
    return {"sec_per_step": elapsed / TIMED_STEPS, "steps_timed": TIMED_STEPS, "timed_sec": elapsed}


def vocoder_gan_step(generator, discriminator, opt_g, opt_d, mel, wave, *, bf16: bool):
    """生成器の出力は、識別器の後の呼び出しまで残るので複製する。"""
    from pipeline.compile_step import clone_tree
    from pipeline.mel import torch_logmel
    from pipeline.vocoder import feature_matching_loss

    mark_step_begin()
    with autocast_bf16(bf16):
        fake = generator(mel)[..., : wave.size(-1)]
    fake = clone_tree(fake).float()
    wave = wave.float()
    opt_d.zero_grad(set_to_none=True)
    real_scores, _real_features = discriminator(wave, return_features=True)
    fake_scores, _fake_features = discriminator(fake.detach(), return_features=True)
    real_scores = clone_tree(real_scores)
    fake_scores = clone_tree(fake_scores)
    loss_d = sum(torch.mean((score - 1) ** 2) for score in real_scores) + sum(torch.mean(score**2) for score in fake_scores)
    loss_d.backward()
    opt_d.step()
    opt_g.zero_grad(set_to_none=True)
    fake_scores, fake_features = discriminator(fake, return_features=True)
    fake_scores = clone_tree(fake_scores)
    fake_features = clone_tree(fake_features)
    _real_scores, real_features = discriminator(wave, return_features=True)
    real_features = clone_tree(real_features)
    mel_loss = F.l1_loss(torch_logmel(fake), torch_logmel(wave))
    loss_g = (
        sum(torch.mean((score - 1) ** 2) for score in fake_scores)
        + feature_matching_loss(real_features, fake_features)
        + 45.0 * mel_loss
    )
    loss_g.backward()
    opt_g.step()
    return loss_g.detach()


def run_vocoder_steps(device: str, *, steps: int, compile_mode: str, batch: int, samples: int) -> dict:
    generator = BigVGANBase44k().to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    opt_g = make_adamw(generator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    opt_d = make_adamw(discriminator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    compiled = True
    try:
        generator_run = maybe_compile(generator, enabled=True)
        discriminator_run = maybe_compile(discriminator, enabled=True)
    except Exception:
        generator_run = generator
        discriminator_run = discriminator
        compiled = False
    frames = samples // 512
    mel = torch.randn(batch, 128, frames, device=device)
    wave = torch.randn(batch, 1, samples, device=device)
    last = None
    for _ in range(steps):
        last = vocoder_gan_step(generator_run, discriminator_run, opt_g, opt_d, mel, wave, bf16=device == "cuda")
    return {
        "steps": steps,
        "finite": bool(last is not None and torch.isfinite(last).all()),
        "compile_mode": compile_mode,
        "compiled": compiled,
    }


def run_acoustic_steps(device: str, *, steps: int, compile_mode: str, batch: int, frames: int, phonemes: int) -> dict:
    model = ShallowDiffusionAcoustic().to(device)
    try:
        model_run = maybe_compile(model, enabled=True)
    except Exception:
        model_run = model
    optimizer = make_adamw(model.parameters(), lr=1e-4, fused=device == "cuda")
    ph = torch.randint(1, 20, (batch, phonemes), device=device)
    pitch = torch.randint(40, 60, (batch, phonemes), device=device)
    dur = torch.full((batch, phonemes), max(1, frames // phonemes), dtype=torch.long, device=device)
    dur[:, -1] += frames - int(dur[0].sum())
    mel = torch.randn(batch, frames, 128, device=device)
    last = None
    model_run.train()
    for _ in range(steps):
        mark_step_begin()
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16(device == "cuda"):
            loss = draft_loss(model_run, (ph, pitch, dur, mel))
        loss.backward()
        optimizer.step()
        last = loss.detach()
    return {
        "steps": steps,
        "finite": bool(last is not None and torch.isfinite(last).all()),
        "compile_mode": compile_mode,
    }


def _time_vocoder(device: str, *, gpu_name: str) -> dict:
    progress(gpu_name, "vocoder model build")
    generator = BigVGANBase44k().to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    opt_g = make_adamw(generator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    opt_d = make_adamw(discriminator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    generator = _compile_model(generator, gpu_name, "vocoder-generator", device)
    discriminator = _compile_model(discriminator, gpu_name, "vocoder-discriminator", device)
    mel = torch.randn(VOCODER_BATCH, 128, 32, device=device)
    wave = torch.randn(VOCODER_BATCH, 1, 16384, device=device)

    def one_step() -> None:
        vocoder_gan_step(generator, discriminator, opt_g, opt_d, mel, wave, bf16=device == "cuda")

    progress(gpu_name, "vocoder warmup start")
    compile_began = time.perf_counter()
    for step in range(3):
        one_step()
        if step == 0:
            _sync()
            progress(gpu_name, f"vocoder compile end {time.perf_counter() - compile_began:.1f}s")
    _sync()
    progress(gpu_name, "vocoder warmup end")
    progress(gpu_name, f"vocoder timed steps start cap={TIMED_STEPS}")
    began = time.perf_counter()
    for _ in range(TIMED_STEPS):
        one_step()
    _sync()
    elapsed = time.perf_counter() - began
    progress(gpu_name, f"vocoder timed steps end {elapsed:.1f}s")
    return {"sec_per_step": elapsed / TIMED_STEPS, "steps_timed": TIMED_STEPS, "timed_sec": elapsed}


def bench_one_gpu(gpu_name: str, root=None) -> dict:
    if root is not None:
        cache = enable_compile_cache(root)
        progress(gpu_name, f"compile cache {cache['arch']} {cache['inductor']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enable_cuda_math()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        progress(gpu_name, f"device {torch.cuda.get_device_name(0)} capability {torch.cuda.get_device_capability()}")
    began = time.perf_counter()
    batch = _fixed_acoustic_batch(device)
    progress(gpu_name, "draft model build")
    draft_model = ShallowDiffusionAcoustic().to(device)
    draft_model = _compile_model(draft_model, gpu_name, "draft", device)
    draft_opt = make_adamw(draft_model.parameters(), lr=1e-4, fused=device == "cuda")
    draft = _time_loss(draft_model, draft_opt, device, draft_loss, batch, gpu_name=gpu_name, label="draft")
    progress(gpu_name, "diffusion model build")
    diff_model = ShallowDiffusionAcoustic().to(device)
    freeze_draft(diff_model)
    diff_model = _compile_model(diff_model, gpu_name, "diffusion", device)
    diff_opt = make_adamw((p for p in diff_model.parameters() if p.requires_grad), lr=1e-4, fused=device == "cuda")
    diffusion = _time_loss(diff_model, diff_opt, device, diffusion_only_loss, batch, gpu_name=gpu_name, label="diffusion")
    vocoder = _time_vocoder(device, gpu_name=gpu_name)
    peak = _peak_gib()
    memory = GPU_MEMORY_GIB[gpu_name]
    fits = peak is None or peak <= memory * 0.95
    rate = gpu_hour_rate(gpu_name)
    acoustic_sec = (draft["sec_per_step"] + diffusion["sec_per_step"]) / 2.0
    wall = time.perf_counter() - began
    estimated = estimate_bench_cost_usd(wall_sec=wall, rate_usd_per_hour=rate)
    progress(gpu_name, f"done wall {wall:.1f}s estimated ${estimated:.3f}")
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
        "wall_sec": wall,
        "estimated_usd": estimated,
        "per_gpu_usd_cap": PER_GPU_USD_CAP,
        "within_half_dollar": estimated <= PER_GPU_USD_CAP,
        "compile": COMPILE_MODE,
        "bf16": device == "cuda",
        "timed_steps_cap": TIMED_STEPS,
    }


def write_gpu_bench(root, rows: list[dict]) -> dict:
    usable = [row for row in rows if row.get("fits_memory") and not row.get("error")]
    chosen = pick_gpu(usable) if usable else None
    estimated = sum(float(row.get("estimated_usd") or 0.0) for row in rows)
    report = {
        "rows": rows,
        "chosen": chosen,
        "estimated_bench_usd": estimated,
        "formula": "steps * sec_per_step / 3600 * (gpu_usd_per_sec + cpu + memory) * 3600",
        "note": "コンパイルキャッシュは GPU の計算能力ごと。A100 は sm80、L40S は sm89、A10 は sm86、H100 は sm90。",
    }
    dest = root / "production" / "bench-gpus.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    import json

    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if chosen is not None:
        save_gpu_choice(root, chosen["gpu"], {"source": "bench-gpus", "usd": chosen})
    return report

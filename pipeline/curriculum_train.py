"""段階ごとの内側の学習。評価はしない。"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pipeline.accel import autocast_bf16, enable_cuda_math, make_adamw
from pipeline.acoustic_dataset import AcousticNpz, collate_acoustic
from pipeline.cost import billed_usd
from pipeline.diffusion import ShallowDiffusionAcoustic, diffusion_loss
from pipeline.loops import onset_grid, decode_mono
from pipeline.production import (
    ACOUSTIC_SEC_PER_STEP,
    STOP_USD,
    VOCODER_SEC_PER_STEP,
    chunk_steps_for_minutes,
    load_ledger,
    record_chunk,
    resume_step,
)
from pipeline.stage1 import train_stage1
from pipeline.train_production import train_vocoder_production


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def train_pattern_stage(root: Path, stage: int, *, steps: int, container_started: float) -> dict:
    if stage == 2:
        paths = sorted((root / "commercial" / "stage2" / "scores").glob("*.ust"))
        # 楽譜そのものは音声ではない。段階 1 の格子を混ぜて、パターンモデルを続ける。
        audio = sorted((root / "commercial" / "raw").glob("*.wav"))[:8]
    elif stage == 5:
        audio = sorted((root / "commercial" / "stage5").glob("*.wav"))
    else:
        raise ValueError("パターンの段階ではない")
    if not audio:
        raise RuntimeError(f"段階 {stage} の音声が無い")
    grids = np.stack([onset_grid(decode_mono(path)) for path in audio])
    out = root / "production" / f"stage{stage}"
    checkpoint = out / "pattern.pt"
    ledger = load_ledger(root / "production" / "ledger.json")
    start = resume_step(ledger, stage)
    report = train_stage1(audio, out, steps=start + steps, resume=checkpoint if checkpoint.exists() else None, device=_device(), grids=grids)
    # train_stage1 は stage1.pt に書く。段階ごとの名前へ移す。
    written = out / "stage1.pt"
    if written.exists():
        written.replace(checkpoint)
    wall = time.time() - container_started
    billed = billed_usd(wall)
    spent = float(ledger.get("spent_usd", 0.0)) + billed
    record_chunk(
        root / "production" / "ledger.json",
        stage=stage,
        steps_done=start + int(report["steps_ran"]),
        sec_per_step=wall / max(1, int(report["steps_ran"])),
        spent_usd=spent,
        wall_sec=wall,
        billed=billed,
    )
    return {"stage": stage, "steps_ran": report["steps_ran"], "gpu_wall_sec": wall, "billed_usd": billed, "scores": len(paths) if stage == 2 else 0}


def train_acoustic_chunk(root: Path, *, steps: int | None, dry_run: bool, container_started: float) -> dict:
    paths = sorted((root / "commercial" / "acoustic").glob("*.npz"))
    if not paths:
        raise RuntimeError("音響の学習データが無い")
    device = _device()
    enable_cuda_math()
    frames = 32 if dry_run else 689
    batch_size = 2 if dry_run else 48
    if steps is None:
        steps = 2 if dry_run else chunk_steps_for_minutes(ACOUSTIC_SEC_PER_STEP)
    ledger_path = root / "production" / "ledger.json"
    ledger = load_ledger(ledger_path)
    spent_before = float(ledger.get("spent_usd", 0.0))
    if spent_before >= STOP_USD or spent_before + (steps * ACOUSTIC_SEC_PER_STEP / 3600.0 * 2.411) > STOP_USD:
        raise RuntimeError("80 ドルの投影停止を超えるので、音響の塊を始めない")
    model = ShallowDiffusionAcoustic().to(device)
    optimizer = make_adamw(model.parameters(), lr=1e-4, fused=device == "cuda")
    checkpoint = root / "production" / "acoustic" / "acoustic.pt"
    start = resume_step(ledger, 4)
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start = int(payload["step"])
    raw = model
    if device == "cuda" and not dry_run:
        model = torch.compile(model, mode="reduce-overhead")
    loader = DataLoader(
        AcousticNpz(paths, frames),
        batch_size=min(batch_size, len(paths)),
        shuffle=True,
        num_workers=2,
        pin_memory=device == "cuda",
        collate_fn=collate_acoustic,
        drop_last=False,
    )
    model.train()
    ran = 0
    last = None
    iterator = iter(loader)
    while ran < steps:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = tuple(tensor.to(device, non_blocking=device == "cuda") for tensor in batch)
        optimizer.zero_grad(set_to_none=True)
        with autocast_bf16(device == "cuda"):
            loss = diffusion_loss(model, batch)
        loss.backward()
        optimizer.step()
        last = loss.detach()
        ran += 1
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": raw.state_dict(), "optimizer": optimizer.state_dict(), "step": start + ran}, checkpoint)
    wall = time.time() - container_started
    billed = billed_usd(wall)
    spent = spent_before + billed
    record_chunk(
        ledger_path,
        stage=4,
        steps_done=start + ran,
        sec_per_step=wall / max(1, ran),
        spent_usd=spent,
        wall_sec=wall,
        billed=billed,
    )
    return {
        "stage": 4,
        "steps_ran": ran,
        "steps_done": start + ran,
        "loss_last": None if last is None else float(last.float().cpu()),
        "gpu_wall_sec": wall,
        "billed_usd": billed,
        "frames": frames,
        "batch": batch_size,
    }


def train_vocoder_chunk(root: Path, *, dry_run: bool, container_started: float) -> dict:
    steps = 2 if dry_run else chunk_steps_for_minutes(VOCODER_SEC_PER_STEP)
    return train_vocoder_production(root, steps=steps, container_started=container_started)

"""段階ごとの内側の学習。評価はしない。1 回の呼び出しは長い区間にする。"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pipeline.accel import autocast_bf16, enable_cuda_math, make_adamw
from pipeline.acoustic_dataset import AcousticNpz, collate_acoustic
from pipeline.acoustic_phases import (
    DIFFUSION_STEP_BUDGET,
    DRAFT_STEP_BUDGET,
    diffusion_only_loss,
    draft_loss,
    freeze_draft,
    loss_plateau,
    next_acoustic_phase,
    resume_phase_step,
)
from pipeline.compile_cache import enable_compile_cache
from pipeline.cost import STOP_USD, billed_usd
from pipeline.diffusion import ShallowDiffusionAcoustic
from pipeline.loops import decode_mono, onset_grid
from pipeline.production import (
    ACOUSTIC_SEC_PER_STEP,
    STRETCH_MINUTES,
    VOCODER_SEC_PER_STEP,
    load_ledger,
    record_chunk,
    resume_step,
    save_ledger,
)
from pipeline.stage1 import train_stage1
from pipeline.train_production import train_vocoder_production


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _stretch_deadline(container_started: float, dry_run: bool) -> float:
    if dry_run:
        return container_started + 3600.0
    return container_started + STRETCH_MINUTES * 60.0


def train_pattern_stage(root: Path, stage: int, *, steps: int, container_started: float, dry_run: bool = False) -> dict:
    if stage == 2:
        paths = sorted((root / "commercial" / "stage2" / "scores").glob("*.ust"))
        audio = sorted((root / "commercial" / "raw").glob("*.wav"))[:8]
    elif stage == 5:
        paths = []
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
    deadline = _stretch_deadline(container_started, dry_run)
    ran_total = 0
    report = {"steps_ran": 0}
    while True:
        report = train_stage1(
            audio,
            out,
            steps=start + ran_total + steps,
            resume=checkpoint if checkpoint.exists() else None,
            device=_device(),
            grids=grids,
        )
        if int(report["steps_ran"]) == 0:
            break
        written = out / "stage1.pt"
        if written.exists():
            written.replace(checkpoint)
        ran_total += int(report["steps_ran"])
        if dry_run or time.time() >= deadline:
            break
    wall = time.time() - container_started
    billed = billed_usd(wall)
    spent = float(ledger.get("spent_usd", 0.0)) + billed
    record_chunk(
        root / "production" / "ledger.json",
        stage=stage,
        steps_done=start + ran_total,
        sec_per_step=wall / max(1, ran_total),
        spent_usd=spent,
        wall_sec=wall,
        billed=billed,
    )
    return {
        "stage": stage,
        "steps_ran": ran_total,
        "gpu_wall_sec": wall,
        "billed_usd": billed,
        "scores": len(paths) if stage == 2 else 0,
        "stretch": True,
    }


def _save_acoustic(path: Path, model, optimizer, step: int, phase: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "phase": phase}, path)


def train_acoustic_chunk(root: Path, *, steps: int | None, dry_run: bool, container_started: float) -> dict:
    paths = sorted((root / "commercial" / "acoustic").glob("*.npz"))
    if not paths:
        raise RuntimeError("音響の学習データが無い")
    enable_compile_cache(root)
    device = _device()
    enable_cuda_math()
    frames = 32 if dry_run else 689
    batch_size = 2 if dry_run else 48
    ledger_path = root / "production" / "ledger.json"
    ledger = load_ledger(ledger_path)
    spent_before = float(ledger.get("spent_usd", 0.0))
    if spent_before >= STOP_USD:
        raise RuntimeError("80 ドルの投影停止を超えるので、音響の区間を始めない")
    acoustic_state = ledger.setdefault("acoustic", {"phase": "draft", "draft_steps": 0, "diffusion_steps": 0, "draft_done": False})
    model = ShallowDiffusionAcoustic().to(device)
    out = root / "production" / "acoustic"
    combined = out / "acoustic.pt"
    deadline = _stretch_deadline(container_started, dry_run)
    loader = DataLoader(
        AcousticNpz(paths, frames),
        batch_size=min(batch_size, len(paths)),
        shuffle=True,
        num_workers=2,
        pin_memory=device == "cuda",
        collate_fn=collate_acoustic,
        drop_last=False,
    )
    ran = 0
    last = None
    phase_reports = []
    while time.time() < deadline:
        phase = next_acoustic_phase(acoustic_state)
        if phase == "diffusion" and not acoustic_state.get("draft_done"):
            raise RuntimeError("下書きが終わるまで拡散は始めない")
        if phase == "draft":
            budget = 2 if dry_run else DRAFT_STEP_BUDGET
            loss_fn = draft_loss
            ckpt = out / "draft.pt"
        else:
            freeze_draft(model)
            budget = 2 if dry_run else DIFFUSION_STEP_BUDGET
            loss_fn = diffusion_only_loss
            ckpt = out / "diffusion.pt"
        start = resume_phase_step({"acoustic": acoustic_state}, phase)
        if start >= budget and phase == "draft":
            acoustic_state["draft_done"] = True
            acoustic_state["phase"] = "diffusion"
            if dry_run:
                break
            continue
        if start >= budget and phase == "diffusion":
            break
        optimizer = make_adamw((parameter for parameter in model.parameters() if parameter.requires_grad), lr=1e-4, fused=device == "cuda")
        if ckpt.exists():
            payload = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(payload["model"])
            if phase == "diffusion":
                freeze_draft(model)
            try:
                optimizer.load_state_dict(payload["optimizer"])
            except Exception:
                pass
            start = int(payload["step"])
        raw = model
        compiled = model
        if device == "cuda":
            from pipeline.compile_step import maybe_compile

            compiled = maybe_compile(model, enabled=True)
        compiled.train()
        if phase == "diffusion":
            model.draft.eval()
        losses: list[float] = []
        phase_ran = 0
        iterator = iter(loader)
        target = 1 if dry_run else budget
        while start + phase_ran < target and time.time() < deadline:
            if steps is not None and ran >= steps:
                break
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            batch = tuple(tensor.to(device, non_blocking=device == "cuda") for tensor in batch)
            from pipeline.compile_step import mark_step_begin

            mark_step_begin()
            optimizer.zero_grad(set_to_none=True)
            with autocast_bf16(device == "cuda"):
                loss = loss_fn(compiled, batch)
            loss.backward()
            optimizer.step()
            last = loss.detach()
            losses.append(float(last.float().cpu()))
            phase_ran += 1
            ran += 1
            if phase == "draft" and not dry_run and loss_plateau(losses):
                break
        _save_acoustic(ckpt, raw, optimizer, start + phase_ran, phase)
        _save_acoustic(combined, raw, optimizer, start + phase_ran, phase)
        if phase == "draft":
            acoustic_state["draft_steps"] = start + phase_ran
            if dry_run or acoustic_state["draft_steps"] >= DRAFT_STEP_BUDGET or loss_plateau(losses):
                acoustic_state["draft_done"] = True
                acoustic_state["phase"] = "diffusion"
        else:
            acoustic_state["diffusion_steps"] = start + phase_ran
            acoustic_state["phase"] = "diffusion"
        phase_reports.append({"phase": phase, "steps_ran": phase_ran, "steps_done": start + phase_ran})
        ledger = load_ledger(ledger_path)
        ledger["acoustic"] = acoustic_state
        save_ledger(ledger_path, ledger)
        if dry_run and phase == "diffusion":
            break
        if steps is not None and ran >= steps:
            break
        if phase == "diffusion" and acoustic_state["diffusion_steps"] >= budget:
            break
        if dry_run and phase == "draft" and acoustic_state.get("draft_done"):
            continue
    wall = time.time() - container_started
    billed = billed_usd(wall)
    spent = spent_before + billed
    record_chunk(
        ledger_path,
        stage=4,
        steps_done=int(acoustic_state.get("draft_steps", 0)) + int(acoustic_state.get("diffusion_steps", 0)),
        sec_per_step=wall / max(1, ran),
        spent_usd=spent,
        wall_sec=wall,
        billed=billed,
    )
    ledger = load_ledger(ledger_path)
    ledger["acoustic"] = acoustic_state
    save_ledger(ledger_path, ledger)
    return {
        "stage": 4,
        "steps_ran": ran,
        "phase": acoustic_state.get("phase"),
        "phases": phase_reports,
        "loss_last": None if last is None else float(last.float().cpu()),
        "gpu_wall_sec": wall,
        "billed_usd": billed,
        "frames": frames,
        "batch": batch_size,
        "stretch": True,
        "draft_done": bool(acoustic_state.get("draft_done")),
    }


def train_vocoder_chunk(root: Path, *, dry_run: bool, container_started: float) -> dict:
    enable_compile_cache(root)
    steps = 2 if dry_run else None
    return train_vocoder_production(root, steps=steps, container_started=container_started, dry_run=dry_run)

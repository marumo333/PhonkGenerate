"""段階ごとの内側の学習。評価はしない。1 回の呼び出しは長い区間にする。

費用の台帳は書かない。外側の CPU が、遠隔呼び出しの待ち時間で記録する。
ここで書くのは、重みと学習の状態だけで、乾式と本番は別の場所に置く。
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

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
)
from pipeline.compile_cache import enable_compile_cache
from pipeline.diffusion import ShallowDiffusionAcoustic
from pipeline.fsio import atomic_torch_save
from pipeline.loops import decode_mono, onset_grid
from pipeline.paths import pdmx_grids_path, progress_path, train_dir
from pipeline.production import (
    STRETCH_MINUTES,
    load_progress,
    record_progress,
    save_ledger,
)
from pipeline.stage1 import checkpoint_step, train_stage1
from pipeline.train_production import train_vocoder_production


ACOUSTIC_CHECKPOINT_EVERY = 2000


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _stretch_deadline(container_started: float, dry_run: bool) -> float:
    if dry_run:
        return container_started + 600.0
    return container_started + STRETCH_MINUTES * 60.0


def _loop_bpm(path: Path) -> float | None:
    meta = path.with_suffix(".json")
    if not meta.exists():
        return None
    bpm = json.loads(meta.read_text(encoding="utf-8")).get("bpm")
    return float(bpm) if bpm else None


def train_pattern_stage(root: Path, stage: int, *, steps: int, container_started: float, dry_run: bool = False) -> dict:
    """自作のループで、指定のステップ数だけ進める。段階 2 は PDMX の商用の曲のリズムも読む。

    取得した音源と非商用の置き場は読まない。
    """
    if stage not in {2, 5}:
        raise ValueError("パターンの段階ではない")
    audio = sorted((root / "commercial" / f"stage{stage}").glob("*.wav"))
    if not audio:
        raise RuntimeError(f"段階 {stage} の音声が無い")
    grids = np.stack([onset_grid(decode_mono(path), bpm=_loop_bpm(path)) for path in audio])
    pdmx_songs = 0
    if stage == 2:
        cached = pdmx_grids_path(root)
        if cached.exists():
            with np.load(cached, allow_pickle=False) as data:
                songs = data["grids"]
            pdmx_songs = len(songs)
            # 自作のループが埋もれないように、PDMX の 3 分の 1 くらいまで繰り返す。
            repeats = max(1, pdmx_songs // (3 * len(grids)))
            grids = np.concatenate([np.tile(grids, (repeats, 1, 1)), songs])
        elif not dry_run:
            raise RuntimeError("段階 2 の PDMX の格子が無い")
    out = train_dir(root, dry_run=dry_run) / f"stage{stage}"
    checkpoint = out / "pattern.pt"
    start = checkpoint_step(checkpoint)
    report = train_stage1(
        audio,
        out,
        steps=start + steps,
        resume=checkpoint if checkpoint.exists() else None,
        device=_device(),
        grids=grids,
    )
    ran_total = int(report["steps_ran"])
    written = out / "stage1.pt"
    if ran_total and written.exists():
        written.replace(checkpoint)
    wall = time.time() - container_started
    record_progress(progress_path(root, dry_run=dry_run), stage=stage, steps_done=start + ran_total, wall_sec=wall)
    return {
        "stage": stage,
        "steps_ran": ran_total,
        "steps_done": start + ran_total,
        "wall_sec": wall,
        "loops": len(audio),
        "pdmx_songs": pdmx_songs,
    }


def _save_acoustic(path: Path, model, optimizer, step: int, phase: str) -> None:
    atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "phase": phase}, path)


def prepare_phase(model: ShallowDiffusionAcoustic, out: Path, phase: str, device: str):
    """段階の重みを読み、最適化器と開始ステップを返す。

    拡散の重みがまだ無いときは、下書きの重みを必ず読む。無ければ止める。
    """
    ckpt = out / ("draft.pt" if phase == "draft" else "diffusion.pt")
    payload = torch.load(ckpt, map_location=device, weights_only=True) if ckpt.exists() else None
    if payload is not None:
        model.load_state_dict(payload["model"])
    elif phase == "diffusion":
        draft = out / "draft.pt"
        if not draft.exists():
            raise RuntimeError("下書きの重みが無いので、拡散の学習を始めない")
        model.load_state_dict(torch.load(draft, map_location=device, weights_only=True)["model"])
    if phase == "diffusion":
        freeze_draft(model)
    optimizer = make_adamw((p for p in model.parameters() if p.requires_grad), lr=1e-4, fused=device == "cuda")
    start = 0
    if payload is not None:
        optimizer.load_state_dict(payload["optimizer"])
        start = int(payload["step"])
    return ckpt, optimizer, start


def train_acoustic_chunk(
    root: Path, *, steps: int | None, dry_run: bool, container_started: float, commit=lambda: None
) -> dict:
    paths = sorted((root / "commercial" / "acoustic").glob("*.npz"))
    if not paths:
        raise RuntimeError("音響の学習データが無い")
    enable_compile_cache(root)
    device = _device()
    enable_cuda_math()
    frames = 32 if dry_run else 689
    batch_size = 2 if dry_run else 48
    state_path = progress_path(root, dry_run=dry_run)
    progress = load_progress(state_path)
    out = train_dir(root, dry_run=dry_run) / "acoustic"
    if dry_run:
        # 乾式は毎回、学習の経路を通す。前の乾式の重みと進みは使わない。
        shutil.rmtree(out, ignore_errors=True)
        progress.pop("acoustic", None)
    acoustic_state = progress.get("acoustic") or {"phase": "draft", "draft_steps": 0, "diffusion_steps": 0, "draft_done": False}
    model = ShallowDiffusionAcoustic().to(device)
    combined = out / "acoustic.pt"
    deadline = _stretch_deadline(container_started, dry_run)
    dataset = AcousticNpz(paths, frames)
    # 楽譜が少なくてもバッチを満たすように繰り返し抽出し、worker は作り直さない。
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=RandomSampler(dataset, replacement=True, num_samples=batch_size * 200),
        num_workers=2,
        persistent_workers=True,
        pin_memory=device == "cuda",
        collate_fn=collate_acoustic,
        drop_last=True,
    )
    ran = 0
    last = None
    phase_reports = []
    finished = False
    while time.time() < deadline:
        phase = next_acoustic_phase(acoustic_state)
        if phase == "draft":
            budget = 1 if dry_run else DRAFT_STEP_BUDGET
            loss_fn = draft_loss
        else:
            budget = 1 if dry_run else DIFFUSION_STEP_BUDGET
            loss_fn = diffusion_only_loss
        ckpt, optimizer, start = prepare_phase(model, out, phase, device)
        if start >= budget:
            if phase == "diffusion":
                finished = True
                break
            acoustic_state["draft_done"] = True
            acoustic_state["phase"] = "diffusion"
            continue
        if device == "cuda":
            from pipeline.compile_step import compile_parts

            compile_parts(model, phase)
        model.train()
        if phase == "diffusion":
            model.draft.eval()
        losses: list[float] = []
        phase_ran = 0
        plateaued = False
        iterator = iter(loader)
        while start + phase_ran < budget and time.time() < deadline:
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
                loss = loss_fn(model, batch)
            loss.backward()
            optimizer.step()
            last = loss.detach()
            losses.append(float(last.float().cpu()))
            phase_ran += 1
            ran += 1
            if phase_ran % ACOUSTIC_CHECKPOINT_EVERY == 0:
                _save_acoustic(ckpt, model, optimizer, start + phase_ran, phase)
                commit()
            if phase == "draft" and not dry_run and loss_plateau(losses, step=start + phase_ran):
                plateaued = True
                break
        _save_acoustic(ckpt, model, optimizer, start + phase_ran, phase)
        _save_acoustic(combined, model, optimizer, start + phase_ran, phase)
        if phase == "draft":
            acoustic_state["draft_steps"] = start + phase_ran
            if plateaued or acoustic_state["draft_steps"] >= budget:
                acoustic_state["draft_done"] = True
                acoustic_state["phase"] = "diffusion"
        else:
            acoustic_state["diffusion_steps"] = start + phase_ran
            acoustic_state["phase"] = "diffusion"
        phase_reports.append({"phase": phase, "steps_ran": phase_ran, "steps_done": start + phase_ran})
        progress = load_progress(state_path)
        progress["acoustic"] = acoustic_state
        save_ledger(state_path, progress)
        if phase == "diffusion" or (steps is not None and ran >= steps):
            break
    wall = time.time() - container_started
    record_progress(
        state_path,
        stage=4,
        steps_done=int(acoustic_state.get("draft_steps", 0)) + int(acoustic_state.get("diffusion_steps", 0)),
        wall_sec=wall,
    )
    return {
        "stage": 4,
        "steps_ran": ran,
        "phase": acoustic_state.get("phase"),
        "phases": phase_reports,
        "loss_last": None if last is None else float(last.float().cpu()),
        "gpu_wall_sec": wall,
        "frames": frames,
        "batch": batch_size,
        "stretch": True,
        "draft_done": bool(acoustic_state.get("draft_done")),
        **({"stopped": "max-steps"} if finished else {}),
    }


def train_vocoder_chunk(root: Path, *, dry_run: bool, container_started: float) -> dict:
    enable_compile_cache(root)
    steps = 2 if dry_run else None
    return train_vocoder_production(root, steps=steps, container_started=container_started, dry_run=dry_run)

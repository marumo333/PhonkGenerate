"""A100 本学習。段階 1、浅い拡散、ボコーダ。チェックポイントから再開する。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.cost import STOP_USD
from pipeline.curriculum import stage_allowed
from pipeline.evaluate import beat_f_measure, detect_tempo_beats
from pipeline.loops import decode_mono
from pipeline.fsio import atomic_path, atomic_torch_save, atomic_write_json
from pipeline.paths import cost_ledger_path, progress_path, train_dir
from pipeline.stage1 import checkpoint_step, grids_from_audio, train_stage1
from pipeline.mel import SAMPLE_RATE
from pipeline.production import (
    CHUNK_STEPS,
    VOCODER_MAX_STEPS,
    load_ledger,
    load_progress,
    record_progress,
    save_ledger,
)
from pipeline.rights import assert_commercial_clean
from pipeline.vocoder import BigVGANBase44k, MultiPeriodDiscriminator

BEAT_F_MIN = 0.90
TEMPO_ERR_MAX = 1.0
PITCH_MIN = 0.90
CER_CAP = 0.20
CER_MARGIN = 0.10


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def commercial_stage_paths(root: Path, stage: int) -> tuple[list[Path], list[dict]]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    items = [
        item
        for item in manifest["items"]
        if item.get("status") == "downloaded" and item.get("stage") == stage and item.get("split") == "commercial"
    ]
    assert_commercial_clean(items)
    paths = [root / item["path"] for item in items if item.get("path")]
    return paths, items


def rhythm_items(items: list[dict]) -> list[dict]:
    """参照テンポがある項目を、判定器の校正に使う。段階の合格には使わない。"""
    return [item for item in items if item.get("rhythm_judge") and item.get("ref_bpm")]


def calibration_checks(item: dict) -> tuple[str, ...]:
    """Freesound はテンポだけ。自作ループはテンポと拍の格子。"""
    if item.get("ref_source") == "synthesis" or str(item.get("id", "")).startswith("synth-"):
        return ("tempo", "beats")
    return ("tempo",)


def stage1_passed(*, generated_audio: bool, generated_ok: bool) -> bool:
    """段階 1 の合格は、モデルが音声を出したあと、その生成音声だけで決める。"""
    return generated_audio and generated_ok


def rhythm_report(root: Path, items: list[dict]) -> dict:
    """ラベルのあるループ音声で、判定器を校正する。段階の合格には使わない。

    Freesound はテンポだけを見る。自作ループはテンポと拍の格子を見る。
    段階 1 のパターンモデルは、まだ音声を出さない。
    """
    judged = rhythm_items(items)
    if not judged:
        return {
            "items": [],
            "passed": False,
            "reason": "参照テンポと参照拍がある項目が無い。",
            "beat_f_min": BEAT_F_MIN,
            "tempo_err_max": TEMPO_ERR_MAX,
        }
    rows = []
    passed = True
    for item in judged:
        row = {"id": item.get("id"), "ref_bpm": item.get("ref_bpm"), "passed": False}
        try:
            path = root / item["path"]
            audio = decode_mono(path, SAMPLE_RATE)
            tempo, beats = detect_tempo_beats(audio, SAMPLE_RATE)
            tempo_error = abs(float(tempo) - float(item["ref_bpm"]))
            checks = calibration_checks(item)
            ok = tempo_error <= TEMPO_ERR_MAX
            row.update({"tempo": tempo, "tempo_error": tempo_error, "checks": list(checks)})
            if "beats" in checks:
                reference = np.asarray(item["ref_beats"], dtype=np.float64)
                f_measure = beat_f_measure(reference, beats)
                ok = ok and f_measure >= BEAT_F_MIN
                row["beat_f"] = f_measure
            row["passed"] = ok
        except Exception as error:
            ok = False
            row["error"] = f"{type(error).__name__}: {error}"
        passed = passed and ok
        rows.append(row)
    return {
        "items": rows,
        "passed": passed,
        "judged": len(rows),
        "beat_f_min": BEAT_F_MIN,
        "tempo_err_max": TEMPO_ERR_MAX,
        "role": "judge-calibration",
        "note": "素材の音声による校正。段階の合格ではない。",
    }


def cache_stage1_grids(root: Path, *, dry_run: bool = False) -> Path:
    """音声から格子を作る。CPU 側で一度だけ行い、A100 では読まない。"""
    paths, items = commercial_stage_paths(root, 1)
    if not paths:
        raise RuntimeError("段階 1 の商用音声が無い。先に prepare-stage1 を実行する。")
    bpms = [item.get("ref_bpm") for item in items if item.get("path")]
    grids = grids_from_audio(paths, bpms)
    dest = train_dir(root, dry_run=dry_run) / "stage1" / "grids.npy"
    with atomic_path(dest) as part:
        np.save(part, grids)
    atomic_write_json(dest.parent / "grid-count.json", {"items": len(items)})
    return dest


def train_stage1_chunk(
    root: Path,
    *,
    chunk_steps: int = CHUNK_STEPS,
    container_started: float | None = None,
    dry_run: bool = False,
    stretch: bool = True,
) -> dict:
    """格子とチェックポイントを読み、学習だけを行う。stretch が偽なら chunk_steps だけ進める。

    再開は重みに記録したステップから行う。中断しても、状態の記録とずれて止まらない。
    """
    from pipeline.production import STRETCH_MINUTES

    began = time.time() if container_started is None else container_started
    paths, items = commercial_stage_paths(root, 1)
    out_dir = train_dir(root, dry_run=dry_run) / "stage1"
    grid_path = out_dir / "grids.npy"
    if not grid_path.exists():
        raise RuntimeError("段階 1 の格子が無い。先に CPU 側で格子を作る。")
    grids = np.load(grid_path)
    checkpoint = out_dir / "stage1.pt"
    start = checkpoint_step(checkpoint)
    deadline = began + (600.0 if dry_run else STRETCH_MINUTES * 60.0)
    ran = 0
    report = {"steps_ran": 0, "loss_last": None}
    while True:
        report = train_stage1(
            paths,
            out_dir,
            steps=start + ran + chunk_steps,
            resume=checkpoint if checkpoint.exists() else None,
            manifest_items=items,
            device=_device(),
            grids=grids,
        )
        ran += int(report["steps_ran"])
        if dry_run or not stretch or int(report["steps_ran"]) == 0 or time.time() >= deadline:
            break
    wall = time.time() - began
    record_progress(progress_path(root, dry_run=dry_run), stage=1, steps_done=start + ran, wall_sec=wall)
    return {
        "stage": 1,
        "device": _device(),
        "steps_ran": ran,
        "steps_done": start + ran,
        "gpu_wall_sec": wall,
        "checkpoint": str(checkpoint),
        "loss_last": report.get("loss_last"),
    }


def calibrate_stage1_once(root: Path) -> dict:
    """参照素材の校正。変わらないので、一度だけ行う。"""
    dest = root / "production" / "stage1-calibration.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    _paths, items = commercial_stage_paths(root, 1)
    report = rhythm_report(root, items)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def train_stage1_production(root: Path, *, chunk_steps: int = CHUNK_STEPS, max_chunks: int = 20) -> dict:
    """手元用。Modal では外側の CPU が塊と校正を分ける。"""
    if not stage_allowed(1, True):
        raise RuntimeError("段階 1 を始められない")
    cache_stage1_grids(root)
    calibration = calibrate_stage1_once(root)
    reports = []
    for _ in range(max_chunks):
        ledger = load_ledger(cost_ledger_path(root))
        if float(ledger.get("spent_usd", 0.0)) >= STOP_USD:
            break
        reports.append(train_stage1_chunk(root, chunk_steps=chunk_steps))
        if stage1_passed(generated_audio=False, generated_ok=False):
            break
        if len(reports) >= max_chunks:
            break
    ledger = load_ledger(root / "production" / "ledger.json")
    summary = {
        "stage": 1,
        "chunks": len(reports),
        "chunk_reports": reports,
        "spent_usd": ledger.get("spent_usd", 0.0),
        "rhythm_calibration": calibration,
        "passed": stage1_passed(generated_audio=False, generated_ok=False),
        "pass_reason": "段階 1 の合格は、モデルが生成した音声のテンポと拍で決める。パターンモデルはまだ音声を出さない。",
    }
    (root / "production" / "stage1-report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _vocoder_paths(root: Path) -> list[Path]:
    from pipeline.dataset_audio import commercial_audio_paths

    paths = commercial_audio_paths(root)
    if not paths:
        raise RuntimeError("ボコーダの学習に使う商用音声が無い")
    return paths


def train_vocoder_production(
    root: Path,
    *,
    steps: int | None = None,
    container_started: float | None = None,
    dry_run: bool = False,
) -> dict:
    from torch.utils.data import DataLoader

    from pipeline.accel import autocast_bf16, enable_cuda_math, make_adamw
    from pipeline.compile_cache import enable_compile_cache
    from pipeline.dataset_audio import (
        VOCODER_CHECKPOINT_EVERY,
        VocoderCache,
        precompute_vocoder_cache,
        vocoder_segment_for_step,
    )
    from pipeline.mel import torch_logmel
    from pipeline.production import STRETCH_MINUTES
    from pipeline.vocoder import feature_matching_loss

    began = time.time() if container_started is None else container_started
    enable_compile_cache(root)
    paths = _vocoder_paths(root)
    work = train_dir(root, dry_run=dry_run)
    cache = precompute_vocoder_cache(work, paths)
    state_path = progress_path(root, dry_run=dry_run)
    device = _device()
    enable_cuda_math()
    generator = BigVGANBase44k().to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    opt_g = make_adamw(generator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    opt_d = make_adamw(discriminator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    out_dir = work / "vocoder"
    checkpoint = out_dir / "vocoder.pt"
    start = 0
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        generator.load_state_dict(payload["generator"])
        discriminator.load_state_dict(payload["discriminator"])
        if "opt_g" in payload:
            opt_g.load_state_dict(payload["opt_g"])
            opt_d.load_state_dict(payload["opt_d"])
        start = int(payload["step"])
    if start >= VOCODER_MAX_STEPS:
        return {"steps_done": start, "stopped": "max-steps"}
    if float(load_ledger(cost_ledger_path(root)).get("spent_usd", 0.0)) >= STOP_USD:
        raise RuntimeError("80 ドルの投影停止を超えるので、ボコーダの区間を始めない")
    deadline = began + (600.0 if dry_run else STRETCH_MINUTES * 60.0)
    step_limit = 2 if dry_run else (steps if steps is not None else VOCODER_MAX_STEPS - start)
    step_limit = min(step_limit, VOCODER_MAX_STEPS - start)
    raw_generator = generator
    raw_discriminator = discriminator
    compiled_segment = None
    loader = None
    iterator = None
    generator_run = generator
    discriminator_run = discriminator
    last = None
    ran = 0
    bf16 = device == "cuda"
    phase_seconds: dict[str, list[float]] = {}
    current_segment = vocoder_segment_for_step(start)

    def rebuild(segment: int):
        nonlocal loader, iterator, generator_run, discriminator_run, compiled_segment
        loader = DataLoader(
            VocoderCache(cache, segment=segment),
            batch_size=16,
            shuffle=True,
            num_workers=2,
            pin_memory=device == "cuda",
            drop_last=True,
        )
        iterator = iter(loader)
        generator_run = raw_generator
        discriminator_run = raw_discriminator
        if device == "cuda":
            from pipeline.compile_step import maybe_compile

            generator_run = maybe_compile(raw_generator, enabled=True)
            discriminator_run = maybe_compile(raw_discriminator, enabled=True)
        generator_run.train()
        discriminator_run.train()
        compiled_segment = segment

    rebuild(current_segment)
    while ran < step_limit and time.time() < deadline:
        segment = vocoder_segment_for_step(start + ran)
        if segment != compiled_segment:
            rebuild(segment)
        step_began = time.time()
        try:
            mel, wave = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            mel, wave = next(iterator)
        mel = mel.to(device, non_blocking=bf16)
        wave = wave.to(device, non_blocking=bf16)
        from pipeline.bench_gpus import vocoder_gan_step

        last = vocoder_gan_step(generator_run, discriminator_run, opt_g, opt_d, mel, wave, bf16=bf16)
        ran += 1
        phase_seconds.setdefault(str(segment), []).append(time.time() - step_began)
        if ran % VOCODER_CHECKPOINT_EVERY == 0:
            atomic_torch_save(
                {
                    "generator": raw_generator.state_dict(),
                    "discriminator": raw_discriminator.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "step": start + ran,
                },
                checkpoint,
            )
    atomic_torch_save(
        {
            "generator": raw_generator.state_dict(),
            "discriminator": raw_discriminator.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "step": start + ran,
        },
        checkpoint,
    )
    wall = time.time() - began
    phase_rates = {
        key: (sum(values) / len(values) if values else None) for key, values in phase_seconds.items()
    }
    progress = load_progress(state_path)
    previous_phases = dict((progress.get("vocoder") or {}).get("phase_sec_per_step") or {})
    previous_phases.update(phase_rates)
    progress["vocoder"] = {
        "steps_done": start + ran,
        "sec_per_step": wall / max(1, ran),
        "gpu_wall_sec": wall,
        "from_scratch": True,
        "batch": 16,
        "segment": vocoder_segment_for_step(start + ran),
        "phase_sec_per_step": previous_phases,
    }
    save_ledger(state_path, progress)
    return {
        "steps_done": start + ran,
        "steps_ran": ran,
        "device": device,
        "loss_last": None if last is None else float(last.cpu()),
        "gpu_wall_sec": wall,
        "batch": 16,
        "segment": vocoder_segment_for_step(max(0, start + ran - 1)),
        "phase_sec_per_step": phase_rates,
        "max_steps": VOCODER_MAX_STEPS,
        "from_scratch": True,
        "items": len(paths),
        "compile": "reduce-overhead" if device == "cuda" else None,
        "stretch": True,
    }

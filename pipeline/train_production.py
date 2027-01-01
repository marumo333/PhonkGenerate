"""A100 本学習。段階 1、浅い拡散、ボコーダ。チェックポイントから再開する。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pipeline.cost import STOP_USD, billed_usd
from pipeline.curriculum import stage_allowed
from pipeline.diffusion import ShallowDiffusionAcoustic, diffusion_loss
from pipeline.evaluate import beat_f_measure, detect_tempo_beats
from pipeline.loops import decode_mono
from pipeline.stage1 import grids_from_audio, train_stage1
from pipeline.mel import HOP, SAMPLE_RATE, wav_to_mel
from pipeline.production import (
    ACOUSTIC_SEC_PER_STEP,
    CHUNK_STEPS,
    VOCODER_MAX_STEPS,
    VOCODER_SEC_PER_STEP,
    allow_chunk,
    finished_stages,
    load_ledger,
    record_chunk,
    resume_step,
)
from pipeline.rights import assert_commercial_clean
from pipeline.stage1 import train_stage1
from pipeline.train_acoustic import synthetic_batch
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


def cache_stage1_grids(root: Path) -> Path:
    """音声から格子を作る。CPU 側で一度だけ行い、A100 では読まない。"""
    paths, items = commercial_stage_paths(root, 1)
    if not paths:
        raise RuntimeError("段階 1 の商用音声が無い。先に prepare-stage1 を実行する。")
    grids = grids_from_audio(paths)
    dest = root / "production" / "stage1" / "grids.npy"
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest, grids)
    (dest.parent / "grid-count.json").write_text(json.dumps({"items": len(items)}) + "\n", encoding="utf-8")
    return dest


def train_stage1_chunk(
    root: Path,
    *,
    chunk_steps: int = CHUNK_STEPS,
    container_started: float | None = None,
    dry_run: bool = False,
) -> dict:
    """A100 の内側。格子とチェックポイントを読み、GPU の学習だけを行う。"""
    from pipeline.production import STRETCH_MINUTES

    began = time.time() if container_started is None else container_started
    ledger_path = root / "production" / "ledger.json"
    ledger = load_ledger(ledger_path)
    paths, items = commercial_stage_paths(root, 1)
    grid_path = root / "production" / "stage1" / "grids.npy"
    if not grid_path.exists():
        raise RuntimeError("段階 1 の格子が無い。先に CPU 側で格子を作る。")
    grids = np.load(grid_path)
    out_dir = root / "production" / "stage1"
    checkpoint = out_dir / "stage1.pt"
    start = resume_step(ledger, 1)
    deadline = began + (3600.0 if dry_run else STRETCH_MINUTES * 60.0)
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
        if dry_run or int(report["steps_ran"]) == 0 or time.time() >= deadline:
            break
    wall = time.time() - began
    spent = float(ledger.get("spent_usd", 0.0)) + billed_usd(wall)
    record_chunk(
        ledger_path,
        stage=1,
        steps_done=start + ran,
        sec_per_step=(wall / ran) if ran else 0.0,
        spent_usd=spent,
        wall_sec=wall,
        billed=billed_usd(wall),
    )
    return {
        "stage": 1,
        "device": _device(),
        "steps_ran": ran,
        "steps_done": start + ran,
        "gpu_wall_sec": wall,
        "billed_usd": billed_usd(wall),
        "spent_usd": spent,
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
        ledger = load_ledger(root / "production" / "ledger.json")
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


def train_acoustic_production(root: Path, *, steps: int | None = None, container_started: float | None = None) -> dict:
    from pipeline.acoustic_data import acoustic_missing

    missing = acoustic_missing(root)
    if missing:
        raise RuntimeError("音響の学習データが足りない: " + " / ".join(missing))
    raise RuntimeError("音響の学習データはあるが、この入口はまだ塊の学習を始めていない")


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
    cache = precompute_vocoder_cache(root, paths)
    ledger_path = root / "production" / "ledger.json"
    ledger = load_ledger(ledger_path)
    device = _device()
    enable_cuda_math()
    generator = BigVGANBase44k().to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    opt_g = make_adamw(generator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    opt_d = make_adamw(discriminator.parameters(), lr=1e-4, fused=device == "cuda", betas=(0.8, 0.99))
    out_dir = root / "production" / "vocoder"
    checkpoint = out_dir / "vocoder.pt"
    start = int(ledger.get("vocoder", {}).get("steps_done", 0))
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
    spent_before = float(ledger.get("spent_usd", 0.0))
    if spent_before >= STOP_USD:
        raise RuntimeError("80 ドルの投影停止を超えるので、ボコーダの区間を始めない")
    deadline = began + (3600.0 if dry_run else STRETCH_MINUTES * 60.0)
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
        if device == "cuda" and not dry_run:
            generator_run = torch.compile(raw_generator, mode="reduce-overhead")
            discriminator_run = torch.compile(raw_discriminator, mode="reduce-overhead")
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
        with autocast_bf16(bf16):
            fake = generator_run(mel)[..., : wave.size(-1)]
        fake = fake.float()
        wave = wave.float()
        opt_d.zero_grad(set_to_none=True)
        real_scores, _real_features = discriminator_run(wave, return_features=True)
        fake_scores, _fake_features = discriminator_run(fake.detach(), return_features=True)
        loss_d = sum(torch.mean((score - 1) ** 2) for score in real_scores) + sum(torch.mean(score**2) for score in fake_scores)
        loss_d.backward()
        opt_d.step()
        opt_g.zero_grad(set_to_none=True)
        fake_scores, fake_features = discriminator_run(fake, return_features=True)
        _real_scores, real_features = discriminator_run(wave, return_features=True)
        mel_loss = F.l1_loss(torch_logmel(fake), torch_logmel(wave))
        loss_g = (
            sum(torch.mean((score - 1) ** 2) for score in fake_scores)
            + feature_matching_loss(real_features, fake_features)
            + 45.0 * mel_loss
        )
        loss_g.backward()
        opt_g.step()
        last = loss_g.detach()
        ran += 1
        phase_seconds.setdefault(str(segment), []).append(time.time() - step_began)
        if ran % VOCODER_CHECKPOINT_EVERY == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "generator": raw_generator.state_dict(),
                    "discriminator": raw_discriminator.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "step": start + ran,
                },
                checkpoint,
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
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
    billed = billed_usd(wall)
    spent = spent_before + billed
    phase_rates = {
        key: (sum(values) / len(values) if values else None) for key, values in phase_seconds.items()
    }
    ledger = load_ledger(ledger_path)
    ledger["spent_usd"] = spent
    ledger["billed_usd"] = float(ledger.get("billed_usd", 0.0)) + billed
    previous_phases = dict((ledger.get("vocoder") or {}).get("phase_sec_per_step") or {})
    previous_phases.update(phase_rates)
    ledger["vocoder"] = {
        "steps_done": start + ran,
        "sec_per_step": wall / max(1, ran),
        "gpu_wall_sec": wall,
        "billed_usd": billed,
        "from_scratch": True,
        "batch": 16,
        "segment": vocoder_segment_for_step(start + ran),
        "phase_sec_per_step": previous_phases,
    }
    ledger.setdefault("chunks", []).append(
        {"stage": "vocoder", "steps_done": start + ran, "gpu_wall_sec": wall, "billed_usd": billed, "spent_usd": spent}
    )
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return {
        "steps_done": start + ran,
        "steps_ran": ran,
        "device": device,
        "loss_last": None if last is None else float(last.cpu()),
        "gpu_wall_sec": wall,
        "billed_usd": billed,
        "spent_usd": spent,
        "batch": 16,
        "segment": vocoder_segment_for_step(max(0, start + ran - 1)),
        "phase_sec_per_step": phase_rates,
        "max_steps": VOCODER_MAX_STEPS,
        "from_scratch": True,
        "items": len(paths),
        "compile": "reduce-overhead" if device == "cuda" else None,
        "stretch": True,
    }

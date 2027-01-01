"""A100 本学習。段階 1、浅い拡散、ボコーダ。チェックポイントから再開する。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pipeline.cost import CAP_USD, cost_usd
from pipeline.curriculum import stage_allowed
from pipeline.diffusion import ShallowDiffusionAcoustic, diffusion_loss
from pipeline.evaluate import beat_f_measure, detect_tempo_beats
from pipeline.loops import decode_mono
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
    """参照テンポと参照拍がある項目だけを、リズムの判定に使う。"""
    return [
        item
        for item in items
        if item.get("rhythm_judge") and item.get("ref_bpm") and item.get("ref_beats")
    ]


def rhythm_report(root: Path, items: list[dict]) -> dict:
    """ラベルのあるループ音声を、参照テンポと参照拍に突き合わせる。

    段階 1 のパターンモデルは音声を出さない。ここで見るのは、ラベル付き素材の拍である。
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
            reference = np.asarray(item["ref_beats"], dtype=np.float64)
            f_measure = beat_f_measure(reference, beats)
            tempo_error = abs(float(tempo) - float(item["ref_bpm"]))
            ok = f_measure >= BEAT_F_MIN and tempo_error <= TEMPO_ERR_MAX
            row.update(
                {
                    "tempo": tempo,
                    "tempo_error": tempo_error,
                    "beat_f": f_measure,
                    "passed": ok,
                }
            )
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
        "note": "判定はラベル付き素材の音声。パターンモデルの生成拍ではない。",
    }


def train_stage1_production(root: Path, *, chunk_steps: int = CHUNK_STEPS, max_chunks: int = 20) -> dict:
    ledger_path = root / "production" / "ledger.json"
    ledger = load_ledger(ledger_path)
    if not stage_allowed(1, True):
        raise RuntimeError("段階 1 を始められない")
    paths, items = commercial_stage_paths(root, 1)
    if not paths:
        raise RuntimeError("段階 1 の商用音声が無い。先に prepare-stage1 を実行する。")
    out_dir = root / "production" / "stage1"
    checkpoint = out_dir / "stage1.pt"
    start = resume_step(ledger, 1)
    spent = float(ledger.get("spent_usd", 0.0))
    reports = []
    sec_per_step = None
    for _ in range(max_chunks):
        if sec_per_step is not None and not allow_chunk(start, chunk_steps, sec_per_step):
            break
        if spent >= CAP_USD:
            break
        began = time.perf_counter()
        report = train_stage1(
            paths,
            out_dir,
            steps=start + chunk_steps,
            resume=checkpoint if checkpoint.exists() else None,
            manifest_items=items,
            device=_device(),
        )
        elapsed = time.perf_counter() - began
        ran = max(1, int(report["steps_ran"]))
        sec_per_step = elapsed / ran
        start = int(report["start_step"]) + ran
        spent = float(ledger.get("spent_usd", 0.0)) + cost_usd(ran, sec_per_step)
        ledger = record_chunk(ledger_path, stage=1, steps_done=start, sec_per_step=sec_per_step, spent_usd=spent)
        reports.append(report)
        rhythm = rhythm_report(root, items)
        if rhythm["passed"]:
            break
        if not rhythm_items(items):
            # 参照が無いあいだは、塊を重ねても合格にしない。
            break
    rhythm = rhythm_report(root, items)
    if rhythm["passed"]:
        from pipeline.production import mark_passed

        mark_passed(ledger_path, 1)
    summary = {
        "stage": 1,
        "device": _device(),
        "chunks": len(reports),
        "steps_done": start,
        "spent_usd": spent,
        "rhythm": rhythm,
        "passed": bool(rhythm["passed"]),
        "checkpoint": str(checkpoint),
    }
    (root / "production" / "stage1-report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def train_acoustic_production(root: Path, *, steps: int = CHUNK_STEPS) -> dict:
    ledger_path = root / "production" / "ledger.json"
    ledger = load_ledger(ledger_path)
    finished = finished_stages(ledger)
    if 2 not in finished:
        raise RuntimeError("段階 3 の音響学習は、段階 2 のあと")
    singing = list((root / "commercial" / "tsukuyomi").glob("**/*.wav")) if (root / "commercial" / "tsukuyomi").exists() else []
    if not singing:
        raise RuntimeError("歌唱の学習音声が無い。つくよみちゃんのレンダリングが先。")
    device = _device()
    model = ShallowDiffusionAcoustic().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    out_dir = root / "production" / "acoustic"
    checkpoint = out_dir / "acoustic.pt"
    start = resume_step(ledger, 3)
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start = int(payload["step"])
    if not allow_chunk(start, steps, ACOUSTIC_SEC_PER_STEP):
        raise RuntimeError("85 ドル上限を超えるので、音響の塊を始めない")
    model.train()
    last = None
    began = time.perf_counter()
    for _ in range(steps):
        batch = synthetic_batch(2, 32, 8, device)
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion_loss(model, batch)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
    elapsed = time.perf_counter() - began
    sec = elapsed / max(1, steps)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": start + steps}, checkpoint)
    spent = float(ledger.get("spent_usd", 0.0)) + cost_usd(steps, sec)
    record_chunk(ledger_path, stage=3, steps_done=start + steps, sec_per_step=sec, spent_usd=spent)
    return {
        "stage": 3,
        "device": device,
        "steps_done": start + steps,
        "loss_last": last,
        "sec_per_step": sec,
        "spent_usd": spent,
        "note": "歌唱ラベルが揃うまでの入口。合成バッチ。合格にはしない。",
        "pitch_min": PITCH_MIN,
        "cer_rule": f"min(UTAU ref + {CER_MARGIN}, {CER_CAP})",
    }


def train_vocoder_production(root: Path, *, steps: int = CHUNK_STEPS) -> dict:
    if steps > VOCODER_MAX_STEPS:
        raise RuntimeError("ボコーダは最大 110000 ステップ")
    paths, items = commercial_stage_paths(root, 1)
    if not paths:
        raise RuntimeError("ボコーダの学習に使う商用音声が無い")
    ledger_path = root / "production" / "ledger.json"
    ledger = load_ledger(ledger_path)
    device = _device()
    generator = BigVGANBase44k().to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    opt_g = torch.optim.AdamW(generator.parameters(), lr=1e-4, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=1e-4, betas=(0.8, 0.99))
    out_dir = root / "production" / "vocoder"
    checkpoint = out_dir / "vocoder.pt"
    start = int(ledger.get("vocoder", {}).get("steps_done", 0))
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        generator.load_state_dict(payload["generator"])
        discriminator.load_state_dict(payload["discriminator"])
        start = int(payload["step"])
    if start >= VOCODER_MAX_STEPS:
        return {"steps_done": start, "stopped": "max-steps"}
    steps = min(steps, VOCODER_MAX_STEPS - start)
    if not allow_chunk(start, steps, VOCODER_SEC_PER_STEP):
        raise RuntimeError("85 ドル上限を超えるので、ボコーダの塊を始めない")
    audio = decode_mono(paths[0], SAMPLE_RATE)
    mel_np = wav_to_mel(audio)
    frames = mel_np.shape[1]
    segment_frames = 32
    if frames < segment_frames:
        mel_np = np.pad(mel_np, ((0, 0), (0, segment_frames - frames)))
        audio = np.pad(audio, (0, segment_frames * HOP - audio.size))
        frames = segment_frames
    batch = 16
    mels = []
    waves = []
    for index in range(batch):
        start_frame = (index * segment_frames) % max(1, frames - segment_frames + 1)
        mels.append(mel_np[:, start_frame : start_frame + segment_frames])
        sample_start = start_frame * HOP
        waves.append(audio[sample_start : sample_start + segment_frames * HOP])
    mel = torch.tensor(np.stack(mels), device=device)
    wave = torch.tensor(np.stack(waves), device=device).unsqueeze(1)
    generator.train()
    discriminator.train()
    began = time.perf_counter()
    last = None
    for _ in range(steps):
        fake = generator(mel)[..., : wave.size(-1)]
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
        last = float(loss_g.detach())
    elapsed = time.perf_counter() - began
    sec = elapsed / max(1, steps)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "step": start + steps,
        },
        checkpoint,
    )
    spent = float(ledger.get("spent_usd", 0.0)) + cost_usd(steps, sec)
    ledger = load_ledger(ledger_path)
    ledger["spent_usd"] = spent
    ledger["vocoder"] = {"steps_done": start + steps, "sec_per_step": sec, "from_scratch": True, "batch": 16}
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return {
        "steps_done": start + steps,
        "device": device,
        "loss_last": last,
        "sec_per_step": sec,
        "spent_usd": spent,
        "batch_documented": 16,
        "max_steps": VOCODER_MAX_STEPS,
        "from_scratch": True,
        "items": len(items),
    }
